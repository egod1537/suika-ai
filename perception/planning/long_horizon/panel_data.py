"""Validate a sealed panel off-host with no model or native simulator import."""

import gzip
import json
from itertools import accumulate

import numpy as np

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest
from planning.spatial.stages import from_episode, summarize

from .curves import identity, load_segment, profile, read
from .protocol import panel, read_protocol
from .statistics import describe

POST = {
    "remaining_at_admission",
    "identity",
    "ended",
    "results",
    "actor_unchanged",
    "stop_reason",
    "episode_count",
}
SENSORS = ("clean", "measured", "coordinates", "missing", "class", "delay_1", "delay_2")


def ledger(entry):
    """Cross-check event order, single-use parents and terminal/cycle accounting."""
    r = entry["replay"]
    g = entry["game"]
    seen = set()
    generated = {}
    n = g["drops"]
    depth = extensions = cross = 0
    ticks = [0, *accumulate(r["ticks"])]
    event_tick = 0
    clears = []
    for m in r["merges"]:
        a, b = sorted([m["first"], m["second"]])
        t = m["tick"]
        i = m["drop"]
        if (
            a == b
            or a in seen
            or b in seen
            or t < event_tick
            or not 1 <= i <= n
            or not ticks[i - 1] < t <= ticks[i]
            or m["id"] != f"{t}-{a}-{b}"
        ):
            raise ValueError("invalid event timing or repeated parent")
        event_tick = t
        seen.update((a, b))
        parents = [generated[v] for v in [m["first"], m["second"]] if v in generated]
        if (
            m["parents"] != [s["id"] for s in parents]
            or m["depth"] != max((s["depth"] for s in parents), default=0) + 1
            or any(s["kind"] != (10 if m["clear"] else m["kind"] - 1) for s in parents)
        ):
            raise ValueError("invalid event lineage")
        if m["child"] is not None:
            if m["child"] in generated or m["child"] in seen:
                raise ValueError("child ID reused")
            generated[m["child"]] = m
        depth = max(depth, m["depth"])
        extensions += int(any(s["drop"] == i for s in parents))
        cross += int(any(s["drop"] != i for s in parents))
        if m["clear"]:
            clears.append(m)
    cs = entry["cycles"]
    if (
        len(cs) != len(clears) + 1
        or sum(c["score_delta"] for c in cs) != g["score"]
        or sum(c["drops"] for c in cs) != n
        or sum(c["ticks"] for c in cs) != g["ticks"]
        or cs[-1]["status"]
        != ("gameover" if g["termination_reason"] == "gameover" else "censored")
        or depth != g["longest_chain"]
        or extensions != g["same_drop_extensions"]
        or cross != g["cross_drop_extensions"]
    ):
        raise ValueError("cycle ledger mismatch")
    for c, m in zip(cs[:-1], clears, strict=True):
        if (
            c["status"] != "clear"
            or c["highest_pair_event"] != m["id"]
            or (c["end_tick"], c["end_drop"]) != (m["tick"], m["drop"])
        ):
            raise ValueError("unmatched removal")
    stage = from_episode(entry)
    if (
        g["first_high_stage_drop"] != next(iter(stage["births"]), None)
        or g["first_clear_drop"] != next(iter(stage["clears"]), None)
        or g["second_clear_drop"] != next(iter(stage["clears"][1:]), None)
        or g["first_clear_tick"] != (clears[0]["tick"] if clears else None)
    ):
        raise ValueError("milestone mismatch")
    return stage


def game(entry, ref, meta, mode):
    g = entry["game"]
    tr = entry["replay"]
    n = g["drops"]
    if (
        entry["identity"] != meta["identity"]
        or entry["actor_sha256"] != meta["actor_sha256"]
        or entry["schema"] != "spatial-policy-replay-v1"
        or entry["mode"] != mode
        or any(
            ref[k] != g[k]
            for k in ("episode", "seed", "drops", "score", "initial_hash", "final_hash")
        )
        or tr["tokens"] != ref["tokens"]
        or tr["final_hash"] != g["final_hash"]
        or (n and tr["hashes"][0] != g["initial_hash"])
        or g["search_calls"]
        or g["decisions"] != n
        or g["waits"]
        or g["telescope_error"] > 1e-7
        or any(type(a) is not int or a < 0 or a >= 512 for a in tr["actions"])
        or any(type(d) is not int or d < 1 for d in tr["ticks"])
    ):
        raise ValueError("action or replay contract")
    ids = []
    for q in entry["decisions"]:
        i = q["drop_id"] - 1
        ids.append(i)
        if (
            not 0 <= i < n
            or q["episode_id"] != g["episode"]
            or q["snapshot"] != tr["hashes"][i]
            or q["elapsed_ticks"] != tr["ticks"][i]
            or q["hold_ticks"] != 16
            or q["wait_ticks"]
            or q["action_bin"] != tr["actions"][i]
            or q["current"] != tr["tokens"][i]
            or q["raw_score_total"] != tr["scores"][i]
            or q["raw_score_delta"]
            != tr["scores"][i] - (tr["scores"][i - 1] if i else 0)
        ):
            raise ValueError("decision history mismatch")
    if ids[:2048] != list(range(min(n, 2048))) or sorted(set(ids)) != ids:
        raise ValueError("missing decision trace")
    raw = {}
    for h in meta["training"]["protocol"]["fixed_drop_horizons"]:
        if n >= h:
            raw[str(h)] = tr["scores"][h - 1]
        elif g["termination_reason"] == "gameover":
            raw[str(h)] = g["score"]
    if raw != g["raw_at"]:
        raise ValueError("fixed-horizon score")
    stage = ledger(entry)
    return g | dict(
        stage=stage,
        tokens=tr["tokens"],
        scores=tr["scores"],
        durations=tr["ticks"],
        terminal=g["termination_reason"] == "gameover",
        fixed_ticks={
            str(h): score_at_tick(tr, h, g["termination_reason"] == "gameover")
            for h in (5000, 10000, 25000)
        },
        action_mean=sum(tr["actions"]) / n if n else None,
        action_edge=sum(a < 102 or a >= 410 for a in tr["actions"]) / n if n else None,
        action_middle=sum(205 <= a < 307 for a in tr["actions"]) / n if n else None,
        removal_drops=[q["drops"] for q in entry["cycles"] if q["status"] == "clear"],
        removal_ticks=[q["ticks"] for q in entry["cycles"] if q["status"] == "clear"],
    )


def score_at_tick(trace, horizon, terminal):
    """Last completed decision at the tick budget. Death carries the final score."""
    n = 0
    for i, t in enumerate(accumulate(trace["ticks"])):
        if t > horizon:
            return trace["scores"][i - 1] if i else 0
        n = t
    return (
        trace["scores"][-1] if (n == horizon or terminal) and trace["scores"] else None
    )


def policy_tag(arm, stage):
    """Keep long-horizon arm B at P4 distinct from spatial treatment B4 at P3."""
    if arm in ("a", "b", "c", "d"):
        return arm + str(stage)
    return "sp-" + arm


def metadata(path):
    rec, study = identity(path)
    ev = study["evaluation"]
    m = read(path / "run_manifest.json")
    p = read_protocol()
    if (
        ev["protocol"] != p
        or ev["panel"] == "screen"
        or m["panel"] != ev["panel"]
        or m["replicate"] != ev["replicate"]
        or m["freeze"] != ev["freeze"]
        or m["seeds"] != panel(p, m["panel"], replicate=m["replicate"])
        or m["job"] != rec["job"]
        or m["git_commit"] != rec["git"]
        or m["config_hash"] != rec["config_hash"]
        or m["stop_reason"] != "completed"
        or m["dirty_flag"]
        or not m["actor_unchanged"]
        or m["lookahead"] != 0
        or not m["deterministic"]
        or m["actor_rng"] is not None
        or digest_obj({k: v for k, v in m.items() if k not in POST}) != m["identity"]
    ):
        raise ValueError("invalid evaluation manifest")
    src = load_segment(path.parent / m["training_job"])
    parent = src["meta"]
    pin = ev["pin"]
    artifacts = src["receipt"]["artifacts"]
    source = artifacts["actor"]
    sha = source["sha256"]
    if pin and "epoch" in pin:
        source = artifacts["checkpoint-index"]
        [point] = [q for q in src["rows"] if q["epoch"] == pin["epoch"] and q["valid"]]
        sha = point["sha256"]
        if pin["state_sha256"] != sha:
            raise ValueError("changed milestone")
    request = read(path / "manifest.json")["request"]
    if m["panel"] == "sensor":
        from experiment_runtime.strategy_evaluation import NOISE

        if ev["source"] != NOISE or request["dataset_id"] != NOISE["id"]:
            raise ValueError("changed error calibration")
    if (
        m["arm"] != parent["design"]["arm"]
        or m["training"] != parent["design"]
        or m["strategy"] != parent["strategy"]
        or m["env"] != parent["env"]
        or m["ppo"] != src["study"]["ppo"]
        or m["train_seed"] != parent["train_seed"]
        or m["profile"] != parent["env_profile"]
        or m["actor_sha256"] != sha
        or request["checkpoint_id"] != source["id"]
        or m["panel"] in ("confirmation", "test")
        and (not pin or not m["freeze"])
        or (
            pin
            and (
                pin["job"] != m["training_job"]
                or pin["actor"] != source["id"]
                or pin["sha256"] != source["sha256"]
                or pin["seed"] != m["train_seed"]
                or pin["arm"] != m["arm"]
            )
        )
    ):
        raise ValueError("wrong training parent")
    stage = m["training"]["stage"]
    tag = policy_tag(m["arm"], stage)
    if m["panel"] == "confirmation":
        tag = pin["name"]
    elif pin and "epoch" in pin:
        if (
            m["arm"] != "a"
            or pin["epoch"] != 0
            or parent["initialization"]["mode"] != "actor"
        ):
            raise ValueError("invalid S0 reference")
        tag = "s0"
    elif m["panel"] == "stage" and m["replicate"] != stage - 1:
        raise ValueError("incompatible evaluation stage")
    return rec, m, tag


def read_panel(path):
    rec, m, tag = metadata(path)
    ref_path = path / "replay_index.json"
    scores = path / "scores.json"
    if (
        not rec["all_games"]
        or digest(ref_path) != rec["artifacts"]["replay-index"]["sha256"]
        or digest(scores) != rec["artifacts"]["scores"]["sha256"]
    ):
        raise ValueError("full sealed panel required")
    sealed = read(scores)
    groups = read(ref_path)
    modes = SENSORS if m["panel"] == "sensor" else ("clean",)
    if set(groups) != set(modes) or m["episode_count"] != len(modes) * len(m["seeds"]):
        raise ValueError("panel dimensions")
    output = {}
    for mode in modes:
        data = []
        if [q["seed"] for q in groups[mode]] != m["seeds"]:
            raise ValueError("environment seed ordering")
        for i, ref in enumerate(groups[mode]):
            name = f"replays/{mode}/{i:03d}.json.gz"
            if (
                ref["episode"] != i
                or ref["file"] != name
                or digest(path / name) != ref["sha256"]
                or rec["files"].get(name) != ref["sha256"]
            ):
                raise ValueError("changed replay")
            with gzip.open(path / name, "rt", encoding="utf-8") as f:
                entry = json.load(f)
            if mode == "clean" and entry["game"] != sealed[i]:
                raise ValueError("score file disagreement")
            data.append(game(entry, ref, m, mode))
        reported = m["results"][mode]
        if reported["stages"] != summarize([r["stage"] for r in data]):
            raise ValueError("inconsistent stage counts")
        if len(sealed) != len(data) or reported["decision_count"] != sum(
            q["decisions"] for q in data
        ):
            raise ValueError("incomplete panel")
        observed = describe(data)
        for k, v in observed.items():
            r = reported["summary"][k]
            if v != r and (
                v is None
                or r is None
                or isinstance(v, dict)
                or not np.allclose(v, r, rtol=1e-8)
            ):
                raise ValueError("different panel statistics " + k)
        output[mode] = data
    return dict(tag=tag, meta=m, cost=profile(path), data=output, receipt=rec)
