"""Verify native Classic intervals while sampling tick-accurate analysis footage.

Run this on the host that produced the replay. Portable files contain only
sampled disk geometry, visible input, outcomes and checksums. No learned state.
"""

import argparse
import csv
import gzip
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from experiment_runtime.contracts import digest_obj
from experiment_runtime.studies import CLASSIC
from perception.data.schemas import digest
from planning.state import Profile

from .futures import HOLD, new_world, step
from .selected import FIXTURE, PROFILE, START, case, desktop
from .supports import disks

STRIDE = 8


def grid_peak(path):
    """Select the highest score across the complete two-resolution, three-depth panel."""
    with path.open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = {
        (s, b, d) for s in range(730000, 730128) for b in (41, 512) for d in (1, 2, 3)
    }
    if (
        len(rows) != len(expected)
        or {(int(q["seed"]), int(q["bins"]), int(q["depth"])) for q in rows} != expected
        or any(q["end"] != "danger_line" for q in rows)
    ):
        raise ValueError("incomplete grid panel")
    row = max(rows, key=lambda q: int(q["score"]))
    bins = int(row["bins"])
    actions = list(map(int, row["trace"].split()))
    if (
        len(actions) != int(row["turns"])
        or not actions
        or any(a not in range(bins) for a in actions)
    ):
        raise ValueError("incomplete grid actions")
    return bins, {
        "kind": "grid",
        "seed": int(row["seed"]),
        "actions": actions,
        "hold": 28,
        "finished": True,
        "score": int(row["score"]),
        "births": list(map(int, row["birth"].split())),
        "removals": list(map(int, row["clear"].split())),
        "label": f"{row['depth']}수 · {row['seed']}",
        "source_sha": digest(path),
    }


def source(kind, path=None):
    if kind in ("student41", "teacher41", "survival41"):
        from planning.grid41.design import HOLD as STUDY_HOLD
        from planning.grid41.design import PROFILE as STUDY_PROFILE
        from planning.grid41.design import world

        item = json.loads(path.read_bytes())
        r = item["game"]
        name = item["id"]
        survival = {
            "base2": "기존 2수",
            "life2": "생존 2수",
            "life16": "생존 16수",
            "gain16": "점수 16수",
        }
        is_survival = kind == "survival41"
        if (
            item["format"]
            != ("classic-life41-v1" if is_survival else "classic-grid41-v1")
            or digest_obj(r) != item["hash"]
            or r["censored"]
            or r["hold"] != STUDY_HOLD
            or r["drops"] != len(r["actions"])
            or len(r["tokens"]) != r["drops"]
            or kind == "student41"
            and not name.startswith(("d2-", "d4-"))
            or kind == "teacher41"
            and name not in ("teacher2", "teacher4")
            or is_survival
            and (name not in survival or not 0 < r["opening"] <= r["drops"])
        ):
            raise ValueError("different grid41 recording")
        if is_survival:
            label = survival[name]
        else:
            n = name[1] if kind == "student41" else name[-1]
            label = f"{n}수 " + ("모방" if kind == "student41" else "탐색")
        if "panel_index" in item:
            label += f" · 시험 {item['panel_index'] + 1}"
        env, p = world()
        env.reset(r["seed"])
        spec = {
            k: r[k]
            for k in (
                "seed",
                "score",
                "ticks",
                "actions",
                "tokens",
                "clears",
                "hold",
                "final",
            )
        }
        if is_survival:
            from planning.grid41.survival import GATE

            mass = 0
            for i, token in enumerate(r["tokens"], 1):
                mass += 1 << token
                if mass >= GATE:
                    break
            if i != r["opening"]:
                raise ValueError("incorrect common opening")
            spec["opening"] = i
            spec["rule"] = survival[name]
        return (
            env,
            p,
            STUDY_PROFILE,
            spec | {"label": label, "finished": True, "source_sha": digest(path)},
        )
    if kind == "grid":
        from merge_sim import Simulator

        bins, run = grid_peak(path)
        # Only the number of action bins differs. PROFILE supplies the same disk offsets.
        with TemporaryDirectory() as folder:
            cfg = Path(folder) / "resolution.json"
            cfg.write_text(
                json.dumps(dict(json.loads(PROFILE.read_bytes()), action_bins=bins)),
                encoding="utf8",
            )
            env = Simulator(str(cfg))
            p = Profile.of(env, cfg, classic=True)
        env.reset(run["seed"])
        return env, p, PROFILE, run
    if kind in ("selected", "left", "right"):
        e, p, r = case()
        actions = list(r["actions"])
        if kind != "selected":
            actions = actions[: START + 3]
            actions[START] = 19 if kind == "left" else 20
        goal = {"selected": r["score"], "left": 3770, "right": 4042}[kind]
        return (
            e,
            p,
            PROFILE,
            {
                "kind": kind,
                "seed": r["seed"],
                "actions": actions,
                "hold": r["delay"],
                "score": goal,
                "clears": 0 if kind == "left" else 1,
                "finished": kind != "right",
                "source_sha": digest(FIXTURE),
                "label": "225",
            },
        )
    e, p = new_world()
    r = json.loads(path.read_bytes())
    if kind == "search":
        if (
            r["arm"] not in ("m0", "m1")
            or r["censored"]
            or not r["terminal"]
            or len(r["actions"]) != len(r["tokens"])
            or r["drops"] != len(r["actions"])
        ):
            raise ValueError("expected a complete MCTS game")
        target = {
            k: r[k] for k in ("score", "seed", "actions", "clears", "tokens", "ticks")
        }
        label = f"{r['arm'].upper()} · {r['episode']:03d}"
    elif kind == "training":
        spec = r["identity"]["spec"]
        # PolicySpec identifies the web sensor profile. The training physics
        # profile and timing are certified independently in the run manifest.
        meta = json.loads(path.with_name("run_manifest.json").read_bytes())
        game = r["games"]["peak"].copy()
        expected = game.pop("sha256")
        if (
            expected != digest_obj(game)
            or r["source"] != "on-policy"
            or spec["actions"] != p.actions
            or spec["hold_ticks"] != HOLD
            or r["job"] != meta["job_id"]
            or meta["env_profile"] != p.config_hash
            or meta["env"]["hold_mode"] != "fixed_drop"
            or meta["env"]["fixed_hold_ticks"] != HOLD
            or spec["radii"] != list(p.radii)
        ):
            raise ValueError("unverified fixed-16 training game")
        target = {k: game[k] for k in ("score", "seed", "actions")}
        label = r["job"]
    else:
        raise ValueError("unknown origin")
    e.reset(target["seed"])
    return (
        e,
        p,
        CLASSIC,
        dict(
            **target,
            kind=kind,
            finished=True,
            hold=HOLD,
            label=label,
            source_sha=digest(path),
        ),
    )


def sample(env, p, profile, turn, action, token, nxt):
    state = env.frame_state()
    return {
        "tick": state["total_ticks"],
        "score": state["score"],
        "turn": turn,
        "action": action,
        "x": env.action_position(action),
        "token": token,
        "following": nxt,
        "ended": env.is_terminated(),
        "balls": [
            [q["k"], round(q["x"], 6), round(q["y"], 6)]
            for q in disks(state["objects"], p, profile)
        ],
    }


def interval(env, action, hold):
    if env.is_finished() or not env.can_drop():
        raise ValueError("invalid start")
    env.begin_desktop_decision_at_position(action, env.action_position(action))
    while not env.is_finished() and not env.can_drop():
        env.tick()
        yield
    for _ in range(hold):
        if env.is_finished():
            break
        env.tick()
        yield


def capture(kind, path=None):
    env, p, profile, run = source(kind, path)
    reference, _, _, _ = source(kind, path)
    paired = kind in ("left", "right")
    if p.hz != 50:
        raise ValueError("wrong timestep")
    frames = []
    events = []
    hashes = []
    frame0 = env.frame_state()
    tick = 0
    for turn, a in enumerate(run["actions"], 1):
        s = env.frame_state()
        token, nxt = s["current_token"], s["next_token"]
        if (
            not 0 <= a < p.actions
            or "tokens" in run
            and token != run["tokens"][turn - 1]
        ):
            raise ValueError("unverified action or fruit")
        if profile == PROFILE or kind in ("student41", "teacher41", "survival41"):
            expected = desktop(reference, p, a, run["hold"])
            merges = expected["events"]
        else:
            merges = step(reference, a)[-1]["merge_events"]
        if paired and turn <= START:
            desktop(env, p, a, run["hold"])
            tick = env.frame_state()["total_ticks"]
        else:

            def take(turn=turn, a=a, token=token, nxt=nxt):
                return sample(env, p, profile, turn, a, token, nxt)

            if not frames:
                frames.append(take())
            for _ in interval(env, a, run["hold"]):
                tick += 1
                if paired or tick % STRIDE == 0:
                    frames.append(take())
            if turn == len(run["actions"]) and frames[-1]["tick"] != tick:
                frames.append(take())
        if (
            env.state_hash() != reference.state_hash()
            or tick != env.frame_state()["total_ticks"]
        ):
            raise ValueError(f"different simulation at turn {turn}")
        hashes.append(env.state_hash())
        events.extend(
            {
                "turn": turn,
                "tick": q["tick"],
                "rank": q["input_type"],
                "gain": q["points"],
            }
            for q in merges
        )
    clears = [q["turn"] for q in events if q["rank"] == 10]
    births = [q["turn"] for q in events if q["rank"] == 9]
    if (
        env.is_finished() != run["finished"]
        or env.is_truncated()
        or env.score != run["score"]
        or env.score != sum(q["gain"] for q in events)
        or tick != run.get("ticks", tick)
        or len(clears) != run.get("clears", len(clears))
        or clears != run.get("removals", clears)
        or births != run.get("births", births)
        or "final" in run
        and env.state_hash() != run["final"]
        or kind == "grid"
        and env.last_result()[-1]["termination_reason"] != "danger_line"
    ):
        raise ValueError("different ending, use the original host and engine")
    if paired:
        if frames[0]["score"] != 3754 or frames[0]["tick"] != 21678:
            raise ValueError("different contrast root")
        events = [q for q in events if q["turn"] > START]
    data = {
        "version": "classic-tick-film-v1",
        "kind": kind,
        "label": run["label"],
        "source_sha": run["source_sha"],
        "trajectory": digest_obj(hashes),
        "profile": p.config_hash,
        "actions": p.actions,
        "hz": p.hz,
        "hold": run["hold"],
        "stride": 1 if paired else STRIDE,
        "width": p.width,
        "height": p.height,
        "danger": frame0["danger_line"],
        "radii": p.radii,
        "score": env.score,
        "drops": turn,
        "ticks": tick,
        "clears": clears,
        "frames": frames,
        "events": events,
    }
    if kind == "survival41":
        data.update(opening=run["opening"], rule=run["rule"])
    verify(data)
    return data


def verify(data):
    frames = data["frames"]
    events = data["events"]
    ticks = [r["tick"] for r in frames]
    lo = ticks[0]
    stride = data["stride"]
    if (
        data["version"] != "classic-tick-film-v1"
        or data["hz"] != 50
        or ticks != [*range(lo, data["ticks"], stride), data["ticks"]]
        or frames[-1]["score"] != data["score"]
        or frames[-1]["turn"] != data["drops"]
        or data["kind"] == "survival41"
        and not 0 < data["opening"] <= data["drops"]
        or sorted(e["tick"] for e in events) != [e["tick"] for e in events]
        or [e["turn"] for e in events if e["rank"] == 10] != data["clears"]
    ):
        raise ValueError("different tick journal")
    i = 0
    score = frames[0]["score"]
    for frame in frames:
        while i < len(events) and events[i]["tick"] <= frame["tick"]:
            score += events[i]["gain"]
            i += 1
        if score != frame["score"] or any(
            k not in range(11) or not math.isfinite(x + y) for k, x, y in frame["balls"]
        ):
            raise ValueError(f"invalid tick {frame['tick']}")
    if i != len(events):
        raise ValueError("unseen events")


def write(path, data):
    verify(data)
    path.parent.mkdir(exist_ok=True, parents=True)
    raw = json.dumps(
        {"sha": digest_obj(data), "data": data}, allow_nan=False, separators=(",", ":")
    )
    path.write_bytes(gzip.compress(raw.encode("utf8"), mtime=0))


def load(path):
    rec = json.loads(gzip.decompress(path.read_bytes()))
    if digest_obj(rec["data"]) != rec["sha"]:
        raise ValueError("changed recording")
    verify(rec["data"])
    return rec["data"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "kind",
        choices=(
            "left",
            "right",
            "selected",
            "search",
            "training",
            "grid",
            "student41",
            "teacher41",
            "survival41",
        ),
    )
    ap.add_argument("output", type=Path)
    ap.add_argument("--source", type=Path)
    args = ap.parse_args()
    if (
        args.kind
        in ("training", "search", "grid", "student41", "teacher41", "survival41")
        and args.source is None
    ):
        ap.error("missing source")
    d = capture(args.kind, args.source)
    write(args.output, d)
    print(
        args.kind,
        d["score"],
        d["ticks"],
        d["clears"],
        len(d["frames"]),
        digest(args.output),
    )
