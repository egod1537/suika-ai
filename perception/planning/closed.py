"""Evaluate a model in a different process from its unprivileged RGB-only actor."""

import json
import time
from collections import Counter, deque

import numpy as np
import torch
import yaml

from experiment_runtime.paths import PROJECT
from experiment_runtime.worker import read
from perception.adapters.display import Display, profile_from_env
from perception.contracts import Profile as CameraProfile
from perception.data.schemas import write_json

from .evaluation import actor_scores
from .isolated import camera
from .metrics import paired, summary
from .policy import Actor, PolicySpec
from .state import CONFIG, Profile, environment, seed_for


def new_scene(p):
    env = environment()
    env.reset(0)
    layout = yaml.safe_load((PROJECT / "configs/dataset_actual.yaml").read_bytes())[
        "layout"
    ]
    if p != profile_from_env(env, json.loads(CONFIG.read_bytes()), layout):
        raise ValueError("camera calibration differs from evaluator")
    return env, Profile.of(env), Display(p)


def still(frame, end, hz):
    return [(end - 4 * i / hz, frame) for i in (3, 2, 1, 0)]


def advance(env, action, t, frames, p, c):
    env.begin_decision(action)
    i = 0
    while True:
        more = env.tick()
        i += 1
        if i % 4 == 0 or not more:
            frames.append((t + i / p.hz, env.frame_state()))
        if not more:
            break
        if not i % 256 and c.stopping():
            raise InterruptedError
    ob, reward, term, trunc, info = env.last_result()
    if i != info["physics_ticks"]:
        raise ValueError("capture and decision clocks differ")
    return ob, reward, term, trunc, info


def play(c, client, scene, idx, n, suite):
    env, p, display = scene
    wall_start = time.perf_counter()
    seed = seed_for("game", suite, c.req.seed, idx)
    ob, _ = env.reset(seed)
    history = deque(still(env.frame_state(), 0.125, p.hz), maxlen=4)
    row = dict(
        episode=idx,
        seed=seed,
        score=0,
        length=0,
        game_ticks=0,
        terminal=False,
        truncated=False,
        error=False,
        max_tier=False,
        reason=None,
        illegal=0,
        no_action=0,
        inputs=0,
        terminal_checks=0,
        terminal_correct=0,
        terminal_hits=0,
        confidence=[],
        ui=[],
        misses=[],
        latency=[],
        stages=[],
        rejections=[],
        actions=[],
    )
    for turn in range(p.max_turns + 1):
        if c.stopping():
            raise InterruptedError
        if row["terminal"] or row["truncated"]:
            response = client.predict(history, display)
            finished = (
                response["phase"] == "game_over"
                and response["proposal"]["action_type"] == "none"
            )
            row["terminal_checks"] += 1
            row["terminal_correct"] += int(finished)
            row["terminal_hits"] = int(finished)
            if response["proposal"]["policy_ready"]:
                row.update(error=True, illegal=1, reason="terminal_proposal")
            break
        if turn == p.max_turns:
            row.update(truncated=True, reason="decision_cap")
            break
        for attempt in range(2):
            result = client.predict(history, display)
            timing = result["timing"]
            a = result["proposal"]
            row["inputs"] += 1
            row["terminal_checks"] += 1
            row["terminal_correct"] += int(result["phase"] == "playing")
            row["stages"].append(timing)
            row["latency"].append(timing["end_to_end_ms"])
            if result.get("objects") is not None:
                row["misses"].append(
                    abs(int(ob["object_mask"].sum()) - result["objects"])
                )
            if a["action_type"] == "drop" and a["policy_ready"]:
                break
            row["rejections"].append(a["rejection_reason"])
            row["no_action"] += 1
            if attempt == 0:
                # The environment explicitly pauses between decisions. Reobserve
                # after 150 ms without advancing physics or substituting GT.
                history = deque(
                    still(env.frame_state(), history[-1][0] + 0.15, p.hz), maxlen=4
                )
        else:
            row.update(error=True, reason="reobservation_exhausted")
            break
        action = a["action_bin"]
        if (
            type(action) is not int
            or not 0 <= action < p.actions
            or not ob["action_mask"][action]
            or abs(env.action_position(action) - a["world_x"]) > 2e-6
            or a["observation_timestamp"] != history[-1][0]
            or timing["end_to_end_ms"] * 0.001
            > a["valid_until"] - a["observation_timestamp"]
        ):
            row.update(error=True, illegal=1, reason="invalid_or_expired_proposal")
            break
        row["confidence"].append(a["confidence"])
        row["ui"].append(a["observation_confidence"])
        row["actions"].append(action)
        ob, r, term, trunc, info = advance(env, action, history[-1][0], history, p, c)
        if c.options.get("record"):
            row.setdefault("decision_hashes", []).append(env.state_hash())
        if info["error"] or info["score"] - row["score"] != r:
            row.update(error=True, reason="physics_error")
            break
        row.update(
            score=info["score"],
            game_ticks=info["total_physics_ticks"],
            length=turn + 1,
            terminal=term,
            truncated=trunc,
            reason=info["termination_reason"],
        )
        row["max_tier"] |= any(
            m["result_type"] == p.K - 1 for m in info["merge_events"]
        )
        c.progress(
            "rgb_only",
            idx,
            n,
            "episodes",
            score=row["score"],
            decisions=turn + 1,
            end_to_end_ms=timing["end_to_end_ms"],
            actor_ms=timing.get("actor_ms"),
            no_action=row["no_action"],
        )
    row["wall_seconds"] = time.perf_counter() - wall_start
    return row


def reports(rows, gt, elapsed, device, suite):
    stats = summary(rows, max(0.001, elapsed))
    deltas = paired(rows, gt)

    def total(k):
        return sum(x[k] for x in rows)

    def mean(k):
        v = [a for r in rows for a in r[k]]
        return float(np.mean(v)) if v else None

    timings = {}
    for row in rows:
        for part in row["stages"]:
            for key, n in part.items():
                timings.setdefault(key, []).append(n)
    costs = {
        k: dict(
            zip(
                ("p50", "p95", "p99"),
                np.percentile(v, [50, 95, 99]).tolist(),
                strict=True,
            )
        )
        for k, v in timings.items()
    }
    gt_summary = summary(gt, max(0.001, elapsed))
    mean_gt = gt_summary.get("score_mean")
    stats.update(
        observation="RGB only",
        device=device,
        mask="observable",
        action_mode="argmax",
        suite=suite,
        gt_score=mean_gt,
        gt_errors=gt_summary["errors"],
        gt_p95_ms=gt_summary["decision_p95_ms"],
        score_drop=-deltas["mean_delta"] if deltas["pairs"] else None,
        mean_with_failures=total("score") / len(rows),
        pairs=deltas["pairs"],
        mcts_calls=0,
        simulation_calls_in_actor=0,
        simulator_installed_in_actor=False,
        illegal=total("illegal"),
        no_action=total("no_action"),
        no_action_rate=total("no_action") / max(1, total("inputs")),
        terminal_accuracy=total("terminal_correct") / max(1, total("terminal_checks")),
        terminal_recall=total("terminal_hits")
        / (total("terminal") + total("truncated"))
        if (total("terminal") + total("truncated"))
        else None,
        confidence=mean("confidence"),
        ui_confidence=mean("ui"),
        count_mae=mean("misses"),
    )
    for k, v in costs.items():
        stats[k.removesuffix("_ms") + "_p95_ms"] = v["p95"]
    return stats, dict(
        timing_ms=costs,
        paired_rgb_minus_gt=deltas,
        gt_score=mean_gt,
        rejections=dict(Counter(v for row in rows for v in row["rejections"])),
    )


def evaluate(c):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    n = c.req.limits.max_episodes
    bundle = c.input("checkpoint")
    device = c.options["device"]
    suite = c.options["suite"]
    state = torch.load(bundle, map_location="cpu", weights_only=True)
    actor = Actor(PolicySpec(**state["spec"]))
    actor.load_state_dict(state["model"])
    scene = new_scene(CameraProfile(**state["camera"]))
    del state
    path = c.path / "gt.json"

    def pulse(i, total):
        c.progress("gt_only", i, total, "episodes")
        if c.stopping():
            c.checkpoint("gt_only", dict(next=0))
            raise InterruptedError

    if path.exists():
        gt = read(path)
    else:
        gt, _ = actor_scores(actor, n, suite=suite, base=c.req.seed, pulse=pulse)
        write_json(path, gt)
    del actor
    rows = []
    warmup = []
    with camera(c, bundle, device) as client:
        env, p, display = scene
        env.reset(seed_for("warmup", c.req.seed))
        for i in range(6):
            data = client.predict(
                still(env.frame_state(), 0.125 + i * 0.25, p.hz), display
            )
            warmup.append(data["timing"]["end_to_end_ms"])
        c.checkpoint("rgb_only", dict(next=0))
        for i in range(n):
            f = c.path / f"rgb-{i:04}.json"
            if not f.exists():
                record = play(c, client, scene, i, n, suite)
                write_json(f, record)
            row = read(f)
            if row["seed"] != gt[i]["seed"] or row["episode"] != i:
                raise ValueError("unpaired evaluation")
            rows.append(row)
            c.checkpoint("rgb_only", dict(next=i + 1))
            c.progress(
                "rgb_only",
                i + 1,
                n,
                "episodes",
                force=True,
                score_mean=float(np.mean([r["score"] for r in rows])),
                errors=sum(r["error"] for r in rows),
            )
            if c.stopping():
                raise InterruptedError
    stats, details = reports(
        rows, gt, sum(r["wall_seconds"] for r in rows), device, suite
    )
    details.update(
        warmup_ms=warmup, summary=stats, isolation=read(c.path / "isolation.json")
    )
    write_json(c.path / "evaluation.json", details)
    c.output("evaluation", "evaluation.json", True)
    if c.options.get("record"):
        from .film import record as record_film

        stats.update(record_film(c, scene, rows[0]))
    for r, a in zip(rows, gt, strict=True):
        for key in ("stages", "ui", "latency", "confidence", "misses", "actions"):
            r.pop(key, None)
        r.pop("decision_hashes", None)
        r["gt_score"] = a["score"]
    write_json(c.path / "scores.json", rows)
    c.output("scores", "scores.json", True)
    return stats
