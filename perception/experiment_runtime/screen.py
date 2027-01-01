"""Counterfactual actor responses on real stored decision crops, never game scores."""

import time
from collections import Counter, defaultdict
from dataclasses import asdict

import numpy as np
import torch

from perception.adapters.external_observation import PublicView
from perception.data.dataset import WindowDataset
from perception.data.provider_simulator import episode_seed
from perception.data.schemas import digest, write_json
from perception.data.validate import tasks
from perception.training.checkpoint import inference_model
from perception.training.motion import distribution as latency
from perception.training.motion import episode_ci
from planning.policy import V2, distribution, load_actor, tensor_inputs
from planning.proposal import public_input
from planning.public_state import FIELDS, preprocessing_hash, visible

from .motion import predictor

SCHEMA = "screen-decisions-v1"


def reference(frame, p):
    """Score-side copy of visible labels. Index within this frame is sufficient."""
    keys = ("current_type", "next_type", "gameplay_state", "can_drop", "drop_x")
    ui = {k: frame["ui"][k] for k in keys}
    objects = [
        dict(
            track_id=i,
            center_xy=[o["x"] / p.width, o["y"] / p.height],
            type_id=o["type_id"],
            confidence=1.0,
            velocity_xy=[o["vx"], o["vy"]],
        )
        for i, o in enumerate(frame["objects"])
        if o["visible_fraction"] > 0 and o["regression_valid"]
    ]
    observation = {
        "profile_id": p.profile_id,
        "schema_version": p.schema,
        "objects": objects,
        "global": ui,
        "validity": dict(
            overflow=False, policy_ready=True, ui_confidence=dict.fromkeys(keys, 1.0)
        ),
    }
    return public_input(observation, p)[0]


def check(ds, e):
    m = ds.manifest
    if (
        m.get("decision_only") is not True
        or m["seed"] != e["collection_seed"]
        or len(ds.episodes) != e["n"]
        or m["windows"] != e["n"] * e["per"]
        or m["frames"] != 4 * m["windows"]
    ):
        raise ValueError("only the sealed validation observation cohort is eligible")
    seen = {
        episode_seed(e[key + "_seed"], i)
        for key in ("previous", "holdout")
        for i in range(e[key + "_n"])
    }
    expected = tasks(m["windows"], e["per"], m["seed"], decision_only=True)
    for ep, t in zip(ds.episodes, expected, strict=True):
        if (
            any(ep[k] != v for k, v in t.items())
            or ep["seed"] in seen
            or ep["starts"] != list(range(0, 4 * e["per"], 4))
        ):
            raise ValueError("unexpected or overlapping observation schedule")
        seen.add(ep["seed"])


def audit_guide(c, e):
    """Include both ready and not-ready frames before admitting the saved-crop cue."""
    from contextlib import closing

    from perception.inference.web_panel import crop_line, guide, is_web

    from .holdout import parent
    from .store import Store

    with closing(Store(readonly=True)) as db:
        src, _ = parent(
            db, e["control"], "vision-dataset", e.get("ordinary", e["source"])
        )
    audit = {}
    for split in ("train", "val"):
        ds = WindowDataset(src.parent, split, [128, 192])
        if (
            not is_web(ds.profile)
            or ds.manifest["board_size"] != [256, 384]
            or not len(ds)
            or any(r["split"] != split for r in ds.episodes)
        ):
            raise ValueError("ordinary camera split required")
        counts = Counter()
        for i in range(len(ds)):
            if c.stopping():
                raise InterruptedError
            frame, row = ds.raw(i)[-1]
            first = guide(frame.ui[3])
            recovered = not first and crop_line(frame.board)
            legal = row["ui"]["can_drop"]
            if not isinstance(legal, bool):
                raise ValueError("unknown release")
            counts.update(
                ready=int(legal),
                locked=int(not legal),
                previous_misses=int(legal and not first),
                misses=int(legal and not first and not recovered),
                recovered=int(legal and recovered),
                false_ready=int(not legal and (first or recovered)),
            )
            c.progress("check_guide", i + 1, len(ds), "windows")
        audit[split] = dict(counts)
    write_json(c.path / "guide.json", audit)
    c.output("guide-report", "guide.json")
    if any(
        min(x["ready"], x["locked"]) < 1 or x["false_ready"] for x in audit.values()
    ):
        raise ValueError("unverified readiness cue")
    return audit


def predict(net, frames, session, *, saved_cue=False):
    """Use the same four-image temporal forward as the RGB proposal worker."""
    net.stream.reset()
    if len(frames) != 4:
        raise ValueError("four crops required")
    p = net.geometry.profile
    for crop, t in frames[:-1]:
        view = PublicView(crop.board, t, session, p.profile_id, dpr=p.dpr)
        net.stream.append(view, crop)
    return net.from_regions(*frames[-1], session, saved_cue=saved_cue)


def sensor(c, e):
    path = c.input("checkpoint")
    if digest(path) != e["detector"]:
        raise ValueError("wrong frozen detector")
    cnn, p, state = inference_model(path, "cpu")
    base = state["baseline"]
    ds = WindowDataset(c.input("dataset").parent, "val", base["size"])
    check(ds, e)
    if ds.profile != p or state["identity"]["dataset_hash"] != e["source"]:
        raise ValueError("camera identity mismatch")
    saved_cue = e.get("saved_cue", False)
    control = audit_guide(c, e) if saved_cue else None
    net = predictor(cnn, p, base, state, ds, "cpu")
    motion = e.get("dynamics")
    if motion:
        from perception.data.motion import replay_frames

        from . import screen_motion

        head, settings, scoring_actor = screen_motion.load(e, ds)
    packed = defaultdict(list)
    records = []
    timing = []
    reasons = Counter()
    for ep in ds.episodes:
        if motion:
            labels = replay_frames(ds, ep, settings, mixed_actor=scoring_actor)
        for start in ep["starts"]:
            if c.stopping():
                raise InterruptedError
            indices = range(start, start + 4)
            frames = [(ds.frame(ep, i)[0], ep["ticks"][i] / p.hz) for i in indices]
            if any(
                ep["ticks"][i] != ep["ticks"][start] + 2 * (i - start) for i in indices
            ):
                raise ValueError("camera cadence")
            begin = time.perf_counter()
            if motion:
                pred, measured = screen_motion.causal(
                    net, frames, ep["episode_id"], head, settings, saved_cue
                )
            else:
                pred = predict(net, frames, ep["episode_id"], saved_cue=saved_cue)
            estimate, confidence, issue = public_input(pred, p)
            ms = (time.perf_counter() - begin) * 1000.0
            # Observe labels only after the camera response has been fixed.
            row = ds.frame(ep, start + 3)[1]
            if row["tick"] != ep["ticks"][start + 3] or row["provenance"]["turn"] < 1:
                raise ValueError("not after an observed release")
            oracle = reference(row, p)
            if oracle is None:
                issue = "missing_reference"
            record = dict(
                episode=ep["index"],
                tick=row["tick"],
                frame=start + 3,
                policy=ep["policy"],
                phase=row["provenance"]["phase"],
                confidence=confidence,
                reason=issue,
                sensor_ms=ms,
                current_ok=bool(
                    pred["global"].get("current_type") == row["ui"]["current_type"]
                ),
                next_ok=bool(pred["global"].get("next_type") == row["ui"]["next_type"]),
            )
            records.append(record)
            if len(records) > 1:
                timing.append(ms)
            if issue:
                reasons[issue] += 1
            else:
                for mode, states in (("estimate", estimate), ("reference", oracle)):
                    for k in FIELDS:
                        packed[f"{mode}_{k}"].append(states[k][0])
                if motion:
                    truth = screen_motion.reference_motion(
                        labels[start + 3], p.max_objects
                    )
                    for mode, (values, validity) in (
                        ("estimate", measured),
                        ("reference", truth),
                    ):
                        packed[mode + "_motion"].append(values)
                        packed[mode + "_motion_valid"].append(validity)
                for k in ("episode", "tick"):
                    packed[k].append(record[k])
            c.progress("estimate", len(records), len(ds), "windows")
    if not packed or len(records) != len(ds):
        raise ValueError("no usable decision windows")
    valid = len(packed["episode"])
    path = c.path / "screen.npz"
    np.savez_compressed(
        path,
        **{k: np.stack(v) for k, v in packed.items()},
        schema=SCHEMA,
        source=ds.hash,
        total=len(records),
        camera=p.profile_id,
        split="val",
        seed=e["collection_seed"],
        detector=e["detector"],
        saved_cue=saved_cue,
        motion_sha=motion["hash"] if motion else "",
    )
    result = dict(
        dynamics=screen_motion.coverage(packed) if motion else None,
        saved_cue=saved_cue,
        control=control,
        windows=len(records),
        episodes=e["n"],
        eligible=valid,
        coverage=valid / len(records),
        refusals=dict(reasons),
        latency_ms=latency(timing),
        warmup_ms=records[0]["sensor_ms"],
        current_accuracy=sum(r["current_ok"] for r in records) / len(records),
        next_accuracy=sum(r["next_ok"] for r in records) / len(records),
        source=ds.hash,
        detector=e["detector"],
        observation="estimated",
    )
    write_json(c.path / "screen.json", dict(summary=result, windows=records))
    c.output("screen-states", path.name)
    c.output("screen-report", "screen.json")
    return result


def policy_response(actor, states, *, motion=None):
    """Accept only the public tensor namespace. Each window follows a confirmed drop."""
    if set(states) != set(FIELDS):
        raise ValueError("nonpublic field")
    spec = actor.spec
    if spec.version == V2:
        states = visible(states, spec, armed=True, successive=0, motion=motion)
    inputs = tensor_inputs(states)
    probs = distribution(actor(inputs), inputs["action_mask"])[0][0].numpy()
    index = int(probs.argmax())
    if not np.isfinite(probs).all() or not states["action_mask"][0, index]:
        raise ValueError("invalid model response")
    return index, probs


def delta(a, b, lo, hi, margin):
    left, x = a
    right, y = b
    if (
        x.shape != y.shape
        or x.shape not in ((512,), (517,))
        or not (0 <= left < len(x) and 0 <= right < len(x))
    ):
        raise ValueError("action shape mismatch")
    drops = max(left, right) < 512
    distance = abs(left - right) * (hi - lo) / 511 if drops else None
    return dict(
        estimated=left,
        reference=right,
        both_drop=drops,
        wait_flip=(left >= 512) != (right >= 512),
        identical=left == right,
        delta_x=distance,
        within=bool(distance <= margin) if drops else None,
        total_variation=float(np.sum(np.abs(x - y)) * 0.5),
    )


def summary(rows, total, seed, draws):
    group = defaultdict(list)
    for r in rows:
        group[r["episode"]].append(r)

    def aggregate(values):
        result = {}
        for key in ("identical", "delta_x", "within", "wait_flip", "total_variation"):
            xs = [r[key] for r in values if r[key] is not None]
            result[key] = float(np.mean(xs)) if xs else None
        return result

    by_game = [dict(episode=k, **aggregate(v)) for k, v in group.items()]
    return dict(
        windows=total,
        eligible=len(rows),
        coverage=len(rows) / total,
        episodes_with_estimate=len(group),
        both_drop=sum(r["both_drop"] for r in rows),
        estimated_waits=sum(r["estimated"] >= 512 for r in rows),
        reference_waits=sum(r["reference"] >= 512 for r in rows),
        episode_ci=episode_ci(by_game, seed, draws),
        **aggregate(rows),
    )


def response(c, s, e):
    path = c.input("checkpoint")
    sha = digest(path)
    actor = load_actor(path, sha)
    spec = actor.spec
    motion = getattr(spec, "feature_set", None) in ("F2", "F3")
    if motion != bool(e.get("motion_sha")) or not spec.x_bounds:
        raise ValueError(
            "require measured motion for motion policies and a matched action decoder"
        )
    ds = c.input("dataset")
    with np.load(ds, allow_pickle=False) as z:
        n = int(z["total"])
        if (
            str(z["schema"]) != SCHEMA
            or str(z["camera"]) != spec.profile_id
            or str(z["split"]) != "val"
            or int(z["seed"]) != e["collection_seed"]
            or n != e["n"] * e["per"]
            or bool(z["saved_cue"] if "saved_cue" in z else False)
            != e.get("saved_cue", False)
            or ("detector" in e and str(z["detector"]) != e["detector"])
        ):
            raise ValueError("unexpected sensor cohort")
        episodes, ticks = z["episode"], z["tick"]
        inputs = {
            mode: {k: z[f"{mode}_{k}"] for k in FIELDS}
            for mode in ("estimate", "reference")
        }
        if not 0 < len(episodes) <= n or any(
            len(x) != len(episodes) for b in inputs.values() for x in b.values()
        ):
            raise ValueError("bad screen sample count")
        source = str(z["source"])
        if motion:
            if (
                str(z["motion_sha"]) != e["motion_sha"]
                or source != e["observations"]
                or str(z["detector"]) != e["detector"]
            ):
                raise ValueError("unmatched decision data")
            dynamics = {
                mode: (z[f"{mode}_motion"], z[f"{mode}_motion_valid"])
                for mode in ("estimate", "reference")
            }
            for k, (v, ok) in dynamics.items():
                mask = inputs[k]["object_mask"]
                if (
                    v.shape != (*mask.shape, 6)
                    or ok.shape != v.shape
                    or ok.dtype != bool
                    or (ok & ~mask[..., None]).any()
                    or not np.isfinite(v).all()
                ):
                    raise ValueError("unexpected measurement layout")

    def evaluate(mode, i, extra=True):
        pair = tuple(x[i : i + 1] for x in dynamics[mode]) if motion and extra else None
        return policy_response(
            actor, {k: v[i : i + 1] for k, v in inputs[mode].items()}, motion=pair
        )

    rows = []
    ablated = []
    cost = []
    for i, (ep, tick) in enumerate(zip(episodes, ticks, strict=True)):
        if c.stopping():
            raise InterruptedError
        begin = time.perf_counter()
        estimate = evaluate("estimate", i)
        cost.append((time.perf_counter() - begin) * 1000)
        oracle = evaluate("reference", i)
        if motion:
            without = evaluate("estimate", i, False)
            ablated.append(
                dict(
                    episode=int(ep),
                    tick=int(tick),
                    **delta(estimate, without, *spec.x_bounds, e["within_world"]),
                )
            )
        rows.append(
            dict(
                episode=int(ep),
                tick=int(tick),
                **delta(estimate, oracle, *spec.x_bounds, e["within_world"]),
            )
        )
        c.progress("responses", i + 1, len(episodes), "windows")
    result = summary(rows, n, s["seeds"]["audit"], s["selection"]["bootstrap"])
    result.update(
        actor=sha,
        sensor=digest(ds),
        source=source,
        actor_ms=latency(cost[1:]),
        warmup_ms=cost[0],
        observation="estimated",
        action_mode="drop_wait" if getattr(spec, "wait_ticks", ()) else "fixed_drop",
        schema=spec.version,
        preprocessing=preprocessing_hash(spec) if spec.version == V2 else None,
        architecture=asdict(spec),
    )
    if motion:
        result["motion_sha"] = e["motion_sha"]
        result["motion_masked"] = summary(
            ablated, n, s["seeds"]["audit"], s["selection"]["bootstrap"]
        )
    write_json(
        c.path / "responses.json",
        dict(summary=result, windows=rows, motion_masked=ablated),
    )
    c.output("responses", "responses.json")
    return result


@torch.inference_mode()
def run(c):
    s = c.options["study"]
    e = s["experiment"]
    torch.set_num_interop_threads(1)
    torch.set_num_threads(c.req.resources.cpu_threads_per_worker)
    if e["split"] != "val":
        raise ValueError("only validation windows")
    return sensor(c, e) if e["kind"] == "sensor" else response(c, s, e)
