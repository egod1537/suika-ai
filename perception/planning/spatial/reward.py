"""Apply Phi over a closed rollout, before GAE, with no change to physics rewards."""

from time import perf_counter

import numpy as np

from .batch import extract
from .config import NAMES, StrategyConfig


def delta(before, after, terminated, duration, gamma, scale):
    if not 0 < gamma <= 1 or not np.isfinite(scale) or scale < 0:
        raise ValueError("invalid potential parameters")
    return scale * (
        np.power(gamma, np.asarray(duration, dtype=np.float64))
        * np.where(terminated, 0.0, after)
        - before
    )


def shape_rollout(raw, inputs, end_input, finals, profile, cfg):
    started = perf_counter()
    study = cfg["study"]
    options = study["spatial"]
    settings = StrategyConfig.from_dict(options["config"])
    if (
        settings.signature != options["config_hash"]
        or study["reward"]["residual_weight"]
        or study["reward"]["double_bonus"]
        or "noise_profile" in cfg
    ):
        raise ValueError("spatial v0.1 requires a clean score baseline")
    mode = options["reward_mode"]
    if mode not in ("score", "legacy", "potential", "strategy_only"):
        raise ValueError("reward mode")
    enable = mode in ("potential", "strategy_only")
    scale = settings.potential_scale if enable else 0.0
    raw["base_reward"] = raw["reward"].copy()
    reward_scale = cfg["reward_scale"]
    danger = study["env"]["danger_line"]

    def scores(b):
        if "spatial_globals" in b and options["feature_mode"] == "object_global":
            return b["spatial_globals"]
        return extract(b, profile, danger, settings)[0]

    before = scores(inputs)
    after = np.roll(before, -1, axis=0)
    after[-1] = scores(end_input)
    # Both terminal and truncated actual next geometries are retained for audits.
    # Only the terminal next potential will be zeroed for learning.
    for key in zip(*np.nonzero(raw["terminated"] | raw["truncated"]), strict=True):
        if key not in finals:
            raise ValueError("missing pre-reset observation")
        after[key] = scores(finals[key])
    if (
        not np.isfinite(before).all()
        or not np.isfinite(after).all()
        or np.any((before < 0) | (before > 1))
        or np.any((after < 0) | (after > 1))
    ):
        raise FloatingPointError("invalid spatial score")
    weights = np.asarray(settings.weights, np.float64)
    e0, e1 = before @ weights, after @ weights
    step = delta(e0, e1, raw["terminated"], raw["duration"], cfg["gamma"], scale)
    raw.update(
        spatial_e=e0.astype(np.float32),
        spatial_next=e1.astype(np.float32),
        spatial_scores=before,
        shaping=step.astype(np.float32),
    )
    if enable:
        raw["potential"][:] = reward_scale * step
        raw["reward"][:] = raw["potential"] + (
            0.0 if mode == "strategy_only" else raw["base_reward"]
        )
    ok = raw["valid"]
    base = raw["base_reward"][ok] / reward_scale
    correction = step[ok]
    absolute = np.abs(correction)
    return dict(
        spatial_s=perf_counter() - started,
        strategy_scale=scale,
        strategy_e=float(e0[ok].mean()),
        strategy_metrics=dict(zip(NAMES, map(float, before[ok].mean(0)), strict=True)),
        base_mean=float(base.mean()),
        base_abs_p95=float(np.quantile(np.abs(base), 0.95)),
        shaping_mean=float(correction.mean()),
        shaping_abs_mean=float(absolute.mean()),
        shaping_abs_p50=float(np.median(absolute)),
        shaping_abs_p95=float(np.quantile(absolute, 0.95)),
        shaping_positive=float((correction > 0).mean()),
        shaping_negative=float((correction < 0).mean()),
        shaping_over_score=float(
            absolute.sum() / max(float(np.abs(base).sum()), 1e-10)
        ),
        train_reward_mean=float(raw["reward"][ok].mean() / reward_scale),
    )
