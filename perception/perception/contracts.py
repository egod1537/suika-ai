"""Capture labels live on the training side of this boundary."""

import math
from dataclasses import asdict, dataclass, field

import numpy as np

SCHEMA = "1"
SIM_SCHEMA = "2"
WEB_RENDERER = "classic-web-512-v1"
STATES = ("playing", "paused", "game_over", "unknown")
UI_KEYS = ("current_type", "next_type", "score", "gameplay_state")


@dataclass(frozen=True)
class Profile:
    profile_id: str = "mock_shapes_v1"
    width: float = 7.2
    height: float = 10.0
    types: int = 8
    spawnable: int = 4
    viewport: tuple = (576, 800)
    # Normalized left, top, right, bottom in the measured viewport.
    board: tuple = (0.0625, 0.10, 0.9375, 0.975)
    ui: tuple = (
        (0, 0, 0.25, 0.09),
        (0.25, 0, 0.5, 0.09),
        (0.5, 0, 0.75, 0.09),
        (0.75, 0, 1, 0.09),
    )
    rotation_visible: bool = False
    hz: int = 120
    cooldown: int = 36
    danger_y: float | None = None
    type_ids: tuple = tuple(range(8))
    policy_version: str = "legacy-5"
    max_objects: int = 128
    action_bins: int = 64
    velocity_reference: float = 10.0
    radii: tuple = ()
    dpr: float = 1.0
    config_hash: str = ""

    @property
    def schema(self):
        return SIM_SCHEMA if self.policy_version == "merge-4" else SCHEMA

    def __post_init__(self):
        for key in ("viewport", "board", "type_ids", "radii"):
            object.__setattr__(self, key, tuple(getattr(self, key)))
        object.__setattr__(self, "ui", tuple(tuple(roi) for roi in self.ui))
        if not (
            0 < self.spawnable <= self.types == len(set(self.type_ids))
            and tuple(self.type_ids) == tuple(range(self.types))
        ):
            raise ValueError("profile needs a dense explicit type vocabulary")
        if (
            any(
                not math.isfinite(n) or n <= 0
                for n in (
                    self.width,
                    self.height,
                    *self.viewport,
                    self.hz,
                    self.max_objects,
                    self.action_bins,
                    self.velocity_reference,
                    self.dpr,
                    *self.radii,
                )
            )
            or len(self.ui) != 4
            or self.policy_version not in ("legacy-5", "merge-4")
            or (
                self.schema == SIM_SCHEMA
                and (len(self.radii) != self.types or not self.config_hash)
            )
        ):
            raise ValueError("invalid profile dimensions")
        for x, y, right, bottom in (self.board, *self.ui):
            if not (0 <= x < right <= 1 and 0 <= y < bottom <= 1):
                raise ValueError("invalid ROI")
            a, b, c, d = self.rect((x, y, right, bottom))
            if c <= a or d <= b:
                raise ValueError("empty ROI")

    def rect(self, roi):
        w, h = self.viewport
        return tuple(round(v * s) for v, s in zip(roi, (w, h, w, h)))

    def image_to_world(self):
        x, y, r, b = self.rect(self.board)
        sx, sy = self.width / (r - x), self.height / (b - y)
        return ((sx, 0.0, -x * sx), (0.0, -sy, b * sy))


@dataclass(frozen=True)
class Label:
    entity_id: int
    type_id: int
    x: float
    y: float
    radius: float
    vx: float | None = None
    vy: float | None = None
    angle: float | None = None
    omega: float | None = None
    visible_fraction: float = 1.0
    has_contacted: bool | None = None
    regression_valid: bool = True


@dataclass
class Snapshot:
    rgb: np.ndarray
    tick: int
    label_tick: int
    timestamp: float
    episode_id: str
    seed: int
    profile_id: str
    config_hash: str
    renderer_version: str
    image_to_world: tuple
    objects: list[Label]
    ui: dict
    provenance: dict = field(default_factory=dict)
    frame_index: int = 0
    schema_version: str = SCHEMA

    def validate(self, profile):
        w, h = profile.viewport
        if (
            self.rgb.dtype != np.uint8
            or self.rgb.shape != (h, w, 3)
            or not self.rgb.flags.c_contiguous
        ):
            raise ValueError("expected contiguous RGB uint8 at profile viewport")
        if (
            self.tick != self.label_tick
            or self.tick < 0
            or self.frame_index < 0
            or not math.isfinite(self.timestamp)
            or (
                self.schema_version == SIM_SCHEMA
                and not math.isclose(
                    self.timestamp, self.tick / profile.hz, abs_tol=1e-9
                )
            )
        ):
            raise ValueError("capture clock mismatch")
        if (
            self.profile_id != profile.profile_id
            or self.schema_version != profile.schema
            or (profile.config_hash and profile.config_hash != self.config_hash)
            or not self.config_hash
            or not self.renderer_version
        ):
            raise ValueError("missing or incompatible capture metadata")
        if not np.allclose(self.image_to_world, profile.image_to_world()):
            raise ValueError("ROI calibration disagrees with capture transform")
        ids = set()
        for o in self.objects:
            if (
                o.type_id not in profile.type_ids
                or o.entity_id in ids
                or o.radius <= 0
                or not 0 <= o.visible_fraction <= 1
            ):
                raise ValueError("invalid object label")
            if not all(math.isfinite(v) for v in asdict(o).values() if v is not None):
                raise ValueError("nonfinite object label")
            if (o.vx is None) != (o.vy is None):
                raise ValueError("partial velocity")
            ids.add(o.entity_id)
        if len(ids) > profile.max_objects:
            raise ValueError("object overflow")
        for key in UI_KEYS[:2]:
            value = self.ui.get(key)
            if value is not None and value not in range(profile.spawnable):
                raise ValueError("invalid UI token")

    def metadata(self):
        return {
            k: ([asdict(o) for o in self.objects] if k == "objects" else v)
            for k, v in vars(self).items()
            if k != "rgb"
        }
