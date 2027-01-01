"""Versioned, immutable weights. Feature extraction always uses the default geometry."""

import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from experiment_runtime.contracts import digest_obj

CONFIG = Path(__file__).resolve().parents[2] / "configs/strategy/spatial_v0_1.json"
NAMES = ("corner", "pair", "ladder", "open", "trap_avoid", "safety")
SUBSETS = {
    "b2": ("corner",),
    "b3": ("pair",),
    "b4": ("ladder",),
    "b5": ("open", "trap_avoid"),
    "b6": ("safety",),
    "b5o": ("open",),
    "b5t": ("trap_avoid",),
    "b3row": ("pair",),
    "b2opp": ("corner",),
}
FEATURES = (
    "left",
    "right",
    "floor",
    "clearance",
    "corner",
    "open",
    "best_pair",
    "trapped",
    "ladder",
)


@dataclass(frozen=True)
class StrategyConfig:
    version: str = "spatial_v0_1"
    weights: tuple = (0.2, 0.25, 0.15, 0.15, 0.10, 0.15)
    pair_matching: str = "greedy"
    ray_samples: int = 64
    corner_side_w: float = 0.12
    corner_floor_h: float = 0.18
    pair_radius_scale: float = 0.75
    blocker_decay: float = 1.5
    ladder_min_edge: float = 0.25
    ladder_max_edges: int = 4
    tolerance: float = 0.0001
    use_row: bool = False
    use_opposite_corner: bool = False
    potential_scale: float = 0.2
    diagnostic_log_interval_decisions: int = 50
    omitted: str | None = None

    def __post_init__(self):
        if self.version != "spatial_v0_1" or self.pair_matching not in (
            "exact",
            "greedy",
        ):
            raise ValueError("unknown spatial schema or matching")
        if len(self.weights) != len(NAMES) or not all(
            0 <= w <= 1 for w in self.weights
        ):
            raise ValueError("invalid spatial weights")
        mass = sum(self.weights)
        if self.omitted is not None:
            if (
                self.omitted not in NAMES
                or self.weights[NAMES.index(self.omitted)] != 0
            ):
                raise ValueError("invalid fixed-scale ablation")
            if not 0 < mass < 1:
                raise ValueError("invalid ablation mass")
        elif not math.isclose(mass, 1.0):
            raise ValueError("spatial weights must sum to one")
        if (
            type(self.ray_samples) is not int
            or not 2 <= self.ray_samples <= 2048
            or type(self.ladder_max_edges) is not int
            or not 2 <= self.ladder_max_edges <= 8
            or type(self.diagnostic_log_interval_decisions) is not int
            or self.diagnostic_log_interval_decisions < 1
            or not 0 < self.ladder_min_edge <= 1
            or not 0 <= self.potential_scale <= 5
            or not all(
                0 < z <= 100
                for z in (
                    self.corner_side_w,
                    self.corner_floor_h,
                    self.pair_radius_scale,
                    self.blocker_decay,
                    self.tolerance,
                )
            )
            or type(self.use_row) is not bool
            or type(self.use_opposite_corner) is not bool
        ):
            raise ValueError("invalid spatial parameters")

    @classmethod
    def from_dict(cls, options):
        options = options.copy()
        w = options.pop("weights")
        if isinstance(w, dict):
            if set(w) != set(NAMES):
                raise ValueError("missing weight")
            w = [w[k] for k in NAMES]
        return cls(weights=tuple(w), **options)

    def as_dict(self):
        return asdict(self) | {"weights": dict(zip(NAMES, self.weights, strict=True))}

    @property
    def signature(self):
        return digest_obj(self.as_dict())

    def subset(self, keep, *, fixed=False):
        if not set(keep) <= set(NAMES) or not keep:
            raise ValueError("invalid strategy subset")
        weights = tuple(
            w if k in keep else 0.0 for k, w in zip(NAMES, self.weights, strict=True)
        )
        removed = set(NAMES) - set(keep)
        if fixed and len(removed) != 1:
            raise ValueError("fixed-scale comparison omits exactly one metric")
        if not sum(weights):
            raise ValueError("empty subset")
        return replace(
            self,
            weights=weights if fixed else tuple(w / sum(weights) for w in weights),
            omitted=removed.pop() if fixed else None,
        )


def resolve_arm(arm, *, scale=None):
    base = StrategyConfig.from_dict(json.loads(CONFIG.read_bytes()))
    cfg = base if scale is None else replace(base, potential_scale=scale)
    if arm in SUBSETS:
        cfg = replace(
            cfg.subset(SUBSETS[arm]),
            use_row=arm == "b3row",
            use_opposite_corner=arm == "b2opp",
        )
    elif arm.startswith("b10-"):
        suffix, name = arm[4:].split("-", 1)
        if suffix not in ("fixed", "norm") or name not in NAMES:
            raise ValueError("unexpected B10 variant")
        cfg = cfg.subset(set(NAMES) - {name}, fixed=suffix == "fixed")
    elif arm not in ("b0", "b1", "b7", "b8", "b8control", "b9", "b11"):
        raise ValueError("unregistered spatial arm")
    reward = "potential"
    if arm in ("b0", "b1", "b8", "b8control"):
        reward = "legacy" if arm == "b0" else "score"
    if arm == "b11":
        reward = "strategy_only"
    feature = {
        "b8": "object_global",
        "b9": "object_global",
        "b8control": "capacity",
    }.get(arm, "none")
    return dict(
        arm=arm,
        reward_mode=reward,
        feature_mode=feature,
        input_mode="observable_gt",
        config=cfg.as_dict(),
        config_hash=cfg.signature,
    )
