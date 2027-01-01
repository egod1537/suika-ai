"""Perturb public observations only, using a locked validation error profile."""

import itertools
import json

import numpy as np


def tags():
    return list(
        itertools.product(
            ("large", "small"),
            ("sparse", "dense"),
            ("", "merge"),
            ("static", "moving", "fast"),
        )
    )


def pools(d):
    # Back off to the closest measured stratum when a rare combination is absent.
    groups = tags()
    choices = {
        i: np.asarray(d["residuals"]["-".join(filter(None, key))], np.float32)
        for i, key in enumerate(groups)
        if "-".join(filter(None, key)) in d["residuals"]
    }
    if not choices:
        raise ValueError("empty residuals")
    cap = max(len(x) for x in choices.values())
    if not 0 < cap <= 512:
        raise ValueError("sample limit")
    out = np.zeros((len(groups), cap, 5), np.float32)
    sizes = []
    for i, key in enumerate(groups):

        def distance(j):
            # Prefer matching speed band, then size, density and last-turn merge.
            return sum(w * (u != v) for u, v, w in zip(key, groups[j], (4, 2, 1, 8)))

        x = choices[min(choices, key=distance)]
        if (
            x.ndim != 2
            or x.shape[1] != 5
            or len(x) < 1
            or not np.isfinite(x[:, [0, 1, 4]]).all()
            or np.isinf(x).any()
            or (x[:, 4] < 0).any()
            or (x[:, 4] > 1).any()
        ):
            raise ValueError("residual sample")
        out[i, : len(x)] = x
        sizes.append(len(x))
    return out, np.asarray(sizes)


class MeasuredNoise:
    """Per-version and per-game seeds decouple pause/resume from sampling order."""

    def __init__(self, path, spec):
        d = json.loads(path.read_bytes())
        if (
            d.get("format") != "validation-residuals-v2"
            or d["split"] != "validation"
            or d["profile"] != spec.profile_id
            or not d["calibrated"]
            or d["windows"] < 1
        ):
            raise ValueError("expected a compatible calibration split")
        for k in ("can_drop", "current_type", "next_type", "gameplay_state"):
            m = d["ui"][k]
            if not m["correct"] == m["total"] > 0:
                raise ValueError("unmodelled UI uncertainty; withhold actions")
        self.spec = spec
        self.samples, self.sizes = pools(d)
        self.confidence = np.array(d["confidence_map"], np.float32)
        self.drop = np.asarray(d["cursor_errors"] or [0.0], np.float32)
        self.small = np.asarray(spec.radii) / spec.width <= 0.05
        # Last class is a missed detection. No empirical claim for unsupported types.
        k = spec.types
        table = np.zeros((k, k + 1))
        self.unseen = []
        for i in range(k):
            known = d["support"][str(i)]
            row = d["class_confusion"].get(str(i), {})
            for name, count in row.items():
                j = k if name == "miss" else int(name)
                if not 0 <= j <= k or count < 0:
                    raise ValueError("confusion entry")
                table[i, j] = count
            if table[i].sum() != known:
                raise ValueError("class support mismatch")
            if not known:
                self.unseen.append(i)
                table[i, i] = 1
        self.cdf = (table / table.sum(1, keepdims=True)).cumsum(1)
        self.cdf[:, -1] = 1.0
        self.extra = np.asarray(d["extra_objects"], np.float32).reshape(-1, 4)
        extras = sum(d["class_confusion"].get("extra", {}).values())
        self.rate = extras / d["windows"]
        if (
            not 0 <= self.rate <= 1
            or (extras and not len(self.extra))
            or self.confidence.shape != (10,)
            or not np.isfinite(self.confidence).all()
            or self.confidence.min() < 0
            or self.confidence.max() > 1
            or not np.isfinite(self.drop).all()
            or not np.isfinite(self.extra).all()
        ):
            raise ValueError("invalid noise profile")
        self.reset(0)

    def reset(self, seed, probability=1.0):
        if not 0 <= probability <= 1:
            raise ValueError("mixture")
        self.prob = probability
        self.rng = np.random.default_rng(seed)
        self.previous = None
        self.counts = dict(
            perturbed_inputs=0,
            perturbed_objects=0,
            missed_objects=0,
            relabeled_objects=0,
            inserted_objects=0,
        )

    def calibrate(self, raw):
        return self.confidence[np.clip((np.asarray(raw) * 10).astype(np.int32), 0, 9)]

    def __call__(self, obs):
        # Arrays can alias BatchSimulator storage. Never modify a caller's arrays.
        b = {k: v.copy() for k, v in obs.items()}
        rng = self.rng
        mask = b["object_mask"]
        counts = mask.sum(1)
        active = rng.random(len(mask)) < self.prob
        # A board gaining fewer than one object since the last decision can
        # indicate a merge. No hidden events or reward enter this adapter.
        recent = np.zeros(len(mask), bool)
        if self.previous is not None and self.previous.shape == counts.shape:
            recent = (counts > 0) & (counts <= self.previous)
        self.previous = counts
        self.counts["perturbed_inputs"] += int(active.sum())
        if not active.any():
            return b
        b["globals"][active, -3] = np.clip(
            b["globals"][active, -3] + rng.choice(self.drop, size=active.sum()),
            0.0,
            1.0,
        )
        rows, cols = np.nonzero(mask & active[:, None])
        obj = b["objects"][rows, cols]
        types = obj[:, 4:].argmax(1)
        speed = np.hypot(obj[:, 2], obj[:, 3]) * self.spec.velocity_reference
        band = np.where(speed < 0.1, 0, np.where(speed < 2.0, 1, 2))
        key = (
            self.small[types] * 12 + (counts[rows] >= 20) * 6 + recent[rows] * 3 + band
        )
        residual = self.samples[key, rng.integers(self.sizes[key])]
        cls = (rng.random((len(obj), 1)) >= self.cdf[types]).sum(1)
        seen = cls < self.spec.types
        self.counts["perturbed_objects"] += len(rows)
        self.counts["missed_objects"] += int((~seen).sum())
        self.counts["relabeled_objects"] += int(((cls != types) & seen).sum())
        obj[:, :4] += np.nan_to_num(residual[:, :4])
        obj[:, :2] = np.clip(obj[:, :2], 0.0, 1.0)
        obj[:, 4:] = 0.0
        obj[np.flatnonzero(seen), cls[seen] + 4] = 1.0
        valid = b["feature_valid"][rows, cols]
        valid[:, 2:4] &= np.isfinite(residual[:, 2:4])
        valid[~seen] = False
        b["objects"][rows, cols] = np.where(valid, obj, 0.0)
        b["object_mask"][rows, cols] = seen
        b["feature_valid"][rows, cols] = valid
        b["confidence"][rows, cols] = self.calibrate(residual[:, 4]) * seen

        for i in np.flatnonzero(active & (rng.random(len(active)) < self.rate)):
            empty = np.flatnonzero(~mask[i])
            if not len(empty):
                continue
            j = empty[0]
            x, y, k, conf = self.extra[rng.integers(len(self.extra))]
            if k not in range(self.spec.types):
                raise ValueError("unknown extra type")
            self.counts["inserted_objects"] += 1
            mask[i, j] = True
            b["objects"][i, j] = 0.0
            b["objects"][i, j, :2] = (x, y)
            b["objects"][i, j, int(k) + 4] = 1.0
            b["feature_valid"][i, j] = True
            b["feature_valid"][i, j, 2:4] = False
            b["confidence"][i, j] = self.calibrate(conf)
        return b
