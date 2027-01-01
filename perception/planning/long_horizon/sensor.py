"""Paired recorded estimates and independently labeled perturbation sensitivity."""

import time
from collections import deque

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from experiment_runtime.screen import SCHEMA, delta, policy_response, summary
from perception.data.schemas import write_json
from planning.noise import MeasuredNoise
from planning.public_state import FIELDS
from planning.spatial.config import NAMES
from planning.spatial.diagnostics import overlay
from planning.spatial.evaluator import evaluate
from planning.spatial.observation import from_public

from .tables import parquet


class Perturb:
    """Ablate one observed detector error at a time. Delay is measured in decisions."""

    def __init__(self, path, spec, mode):
        self.mode = mode
        if mode not in (
            "coordinates",
            "missing",
            "class",
            "delay_1",
            "delay_2",
            "measured",
        ):
            raise ValueError("sensor mode")
        self.measured = MeasuredNoise(path, spec)
        self.unseen = self.measured.unseen
        self.reset(0)

    def reset(self, seed):
        self.measured.reset(seed)
        self.counts = {k: 0 for k in self.measured.counts} | dict(delayed=0)
        self.history = deque(
            maxlen=int(self.mode[-1]) if self.mode.startswith("delay") else 1
        )

    def __call__(self, b):
        if self.mode.startswith("delay"):
            out = {k: v.copy() for k, v in b.items()}
            fields = ("objects", "object_mask", "feature_valid", "confidence")
            if len(self.history) == self.history.maxlen:
                out.update(self.history[0])
                self.counts["delayed"] += len(b["objects"])
            self.history.append({k: b[k].copy() for k in fields})
            return out
        noisy = self.measured(b)
        if self.mode == "measured":
            self.counts.update(self.measured.counts)
            return noisy
        good = b["object_mask"] & noisy["object_mask"]
        out = {k: v.copy() for k, v in b.items()}
        self.counts["perturbed_inputs"] += len(b["objects"])
        if self.mode == "coordinates":
            out["objects"][good, :2] = noisy["objects"][good, :2]
            self.counts["perturbed_objects"] += int(good.sum())
        if self.mode == "missing":
            missing = b["object_mask"] & ~noisy["object_mask"]
            out["object_mask"][missing] = False
            for k in ("objects", "feature_valid", "confidence"):
                out[k][missing] = 0
            self.counts["missed_objects"] += int(missing.sum())
        if self.mode == "class":
            changed = good & (b["objects"][..., 4:] != noisy["objects"][..., 4:]).any(2)
            out["objects"][changed, 4:] = noisy["objects"][changed, 4:]
            self.counts["relabeled_objects"] += int(changed.sum())
        return out


def compare_objects(ref, est):
    # A single minimum-token diameter in the same calibrated coordinate frame.
    a = np.array([(o.x, o.y) for o in ref.objects]).reshape(-1, 2)
    b = np.array([(o.x, o.y) for o in est.objects]).reshape(-1, 2)
    dist = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    valid = dist <= 2 * ref.radii[0]
    i, j = linear_sum_assignment(np.where(valid, dist, 1000.0))
    selected = valid[i, j]
    i, j = i[selected], j[selected]
    return dict(
        objects=len(a),
        matched=len(i),
        missing=len(a) - len(i),
        extra=len(b) - len(i),
        xy_error=float(np.sum(dist[i, j])),
        bad_type=sum(
            ref.objects[q].kind != est.objects[v].kind
            for q, v in zip(i, j, strict=True)
        ),
    )


@torch.inference_mode()
def compare(actor, path, study, pulse=lambda *_: None):
    spec = actor.spec
    with np.load(path, allow_pickle=False) as z:
        if (
            str(z["schema"]) != SCHEMA
            or str(z["camera"]) != spec.profile_id
            or str(z["split"]) != "val"
            or not bool(z["saved_cue"])
            or str(z["motion_sha"])
        ):
            raise ValueError("incorrect paired visual cohort")
        meta = {
            k: str(z[k]) for k in ("schema", "camera", "detector", "source", "split")
        }
        episodes, ticks, total = z["episode"], z["tick"], int(z["total"])
        arrays = {
            m: {k: z[f"{m}_{k}"] for k in FIELDS} for m in ("reference", "estimate")
        }
    records = []
    frames = []
    times = []
    for i, (episode, tick) in enumerate(zip(episodes, ticks, strict=True)):
        pulse(i, len(ticks))
        states = {
            mode: {k: v[i : i + 1] for k, v in data.items()}
            for mode, data in arrays.items()
        }
        t = time.perf_counter()
        estimate = policy_response(actor, states["estimate"])
        times.append(1000 * (time.perf_counter() - t))
        ref = policy_response(actor, states["reference"])
        row = delta(estimate, ref, *spec.x_bounds, spec.radii[0])
        observations = [
            from_public(
                {k: v[0] for k, v in states[m].items()},
                spec,
                study["env"]["danger_line"],
                tick=int(tick),
                estimated=m == "estimate",
            )
            for m in ("reference", "estimate")
        ]
        actual, prediction = observations
        a, b = map(evaluate, observations)
        row.update(
            episode=int(episode),
            tick=int(tick),
            sensor_ms=times[-1],
            e_reference=a.total,
            e_estimated=b.total,
            rejected=prediction.rejected,
            **compare_objects(actual, prediction),
        )
        for key in NAMES:
            row[key + "_absolute_error"] = abs(a.features[key] - b.features[key])
        records.append(row)
        if len(frames) < 1 or i % 40 == 0:
            frames.append(
                dict(
                    episode=int(episode),
                    tick=int(tick),
                    reference=overlay(actual, a),
                    estimate=overlay(prediction, b),
                    reference_bin=ref[0],
                    estimate_bin=estimate[0],
                    bounds=spec.x_bounds,
                )
            )
    metrics = summary(records, total, 55903, 10000)
    hits = sum(r["matched"] for r in records)
    metrics.update(
        unknown=total - len(records),
        latency_ms=np.percentile(times, [50, 95, 99]).tolist(),
        objects=sum(r["objects"] for r in records),
        matched=hits,
        missed=sum(r["missing"] for r in records),
        extra=sum(r["extra"] for r in records),
        rejected=sum(r["rejected"] for r in records),
        mean_position_error=sum(r["xy_error"] for r in records) / hits
        if hits
        else None,
        class_error=sum(r["bad_type"] for r in records) / hits if hits else None,
        e_mae=float(
            np.mean([abs(r["e_reference"] - r["e_estimated"]) for r in records])
        ),
        component_mae={
            k: float(np.mean([r[k + "_absolute_error"] for r in records]))
            for k in NAMES
        },
    )
    return dict(sensor=meta, summary=metrics, frames=frames), records


def screen_job(c, actor, study):
    def pulse(i, n):
        if c.stopping():
            raise InterruptedError
        c.progress("paired-estimate", i, n, "decisions")

    out, rows = compare(actor, c.input("dataset"), study, pulse)
    parquet(c.path / "visual_estimates.parquet", rows)
    c.output("estimated-actions", "visual_estimates.parquet")
    write_json(c.path / "paired_visual.json", out)
    c.output("paired-visual", "paired_visual.json")
    return out["summary"] | dict(
        actor=c.req.checkpoint_id, lookahead=0, observation="paired-recording"
    )
