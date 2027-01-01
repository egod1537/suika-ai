"""Read-only adapter. Distances in a single world frame, positive y points up."""

import math
from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True, slots=True)
class SpatialObject:
    object_id: int | None
    kind: int
    x: float
    y: float
    radius: float
    vx: float | None = None
    vy: float | None = None
    first_contact: bool | None = None
    confidence: float | None = None


@dataclass(frozen=True, slots=True)
class SpatialObservation:
    objects: tuple[SpatialObject, ...]
    board_left: float
    board_right: float
    floor_y: float
    danger_y: float
    radii: tuple[float, ...]
    current_kind: int | None = None
    next_kind: int | None = None
    tick: int = 0
    terminated: bool = False
    truncated: bool = False
    estimated: bool = False
    rejected: int = 0
    drop_bounds: tuple[float, float] | None = None
    spawn_y: float | None = None
    timer_fraction: float | None = None
    capacity: int = 128

    @property
    def width(self):
        return self.board_right - self.board_left

    @property
    def height(self):
        return self.danger_y - self.floor_y

    def __post_init__(self):
        w, h = self.width, self.height
        if (
            not all(math.isfinite(x) for x in (w, h))
            or min(w, h) <= 0
            or len(self.radii) < 2
            or any(not 0 < r <= w / 2 for r in self.radii)
            or any(a > b for a, b in zip(self.radii[:-1], self.radii[1:], strict=True))
            or self.capacity < 1
            or len(self.objects) > self.capacity
            or self.tick < 0
            or self.rejected < 0
        ):
            raise ValueError("invalid geometry, capacity or time")
        if (
            self.drop_bounds is not None
            and not self.board_left
            <= self.drop_bounds[0]
            <= self.drop_bounds[1]
            <= self.board_right
        ):
            raise ValueError("invalid drop bounds")
        if self.spawn_y is not None and (
            not math.isfinite(self.spawn_y) or self.spawn_y <= self.floor_y
        ):
            raise ValueError("invalid spawn height")
        if self.timer_fraction is not None and not 0 <= self.timer_fraction <= 1:
            raise ValueError("invalid timer")
        for k in (self.current_kind, self.next_kind):
            if k is not None and (
                type(k) is not int or k not in range(len(self.radii))
            ):
                raise ValueError("invalid public preview")
        ids = set()
        clean = []
        for o in self.objects:
            identifier = o.object_id
            valid = (
                (
                    identifier is None
                    or (
                        type(identifier) is int
                        and identifier >= 0
                        and identifier not in ids
                    )
                )
                and type(o.kind) is int
                and o.kind in range(len(self.radii))
                and math.isclose(
                    o.radius, self.radii[o.kind], rel_tol=1e-5, abs_tol=1e-7
                )
                and 0 < o.radius <= w / 2
                and self.board_left <= o.x <= self.board_right
                and self.floor_y
                <= o.y
                <= max(self.danger_y, self.spawn_y or self.danger_y)
                + 2 * self.radii[-1]
                and all(z is None or math.isfinite(z) for z in (o.vx, o.vy))
                and (o.first_contact is None or type(o.first_contact) is bool)
                and (o.confidence is None or 0 <= o.confidence <= 1)
            )
            if not valid:
                if not self.estimated:
                    raise ValueError("invalid GT object or duplicate identity")
                continue
            clean.append(o)
            if identifier is not None:
                ids.add(identifier)
        object.__setattr__(
            self, "rejected", self.rejected + len(self.objects) - len(clean)
        )
        object.__setattr__(self, "objects", tuple(clean))
        object.__setattr__(self, "radii", tuple(self.radii))


def from_image(objects, *, image_floor, pixels_per_unit, image_left=0.0, **board):
    """Rectified image measurements. Anisotropic pixels require prior calibration."""
    if not math.isfinite(pixels_per_unit) or pixels_per_unit <= 0:
        raise ValueError("invalid image scale")
    scale = pixels_per_unit
    converted = tuple(
        replace(
            o,
            x=board["board_left"] + (o.x - image_left) / scale,
            y=board["floor_y"] + (image_floor - o.y) / scale,
            radius=o.radius / scale,
            vx=None if o.vx is None else o.vx / scale,
            vy=None if o.vy is None else -o.vy / scale,
        )
        for o in objects
    )
    return SpatialObservation(objects=converted, estimated=True, **board)


def from_public(ob, profile, danger_y, *, estimated=False, **context):
    """Accept a single normalized native or public GameState, ignoring unused slots."""
    objects = np.asarray(ob["objects"])
    mask = np.asarray(ob["object_mask"])
    k, s = len(profile.radii), profile.S if hasattr(profile, "S") else profile.spawnable
    if (
        mask.dtype != bool
        or objects.shape != (profile.cap, 4 + k)
        or mask.shape != (profile.cap,)
    ):
        raise ValueError("invalid public geometry shape")
    rows = []
    valid = ob.get("feature_valid")
    conf = ob.get("confidence")
    velocity = (
        profile.velocity if hasattr(profile, "velocity") else profile.velocity_reference
    )
    rejected = 0
    for i in np.flatnonzero(mask):
        r = objects[i]
        types = r[4:]
        if (
            not np.isin(types, [0, 1]).all()
            or types.sum() != 1
            or valid is not None
            and (not valid[i, :2].all() or not valid[i, 4 + types.argmax()])
        ):
            if not estimated:
                raise ValueError("invalid public object")
            rejected += 1
            continue
        kind = int(types.argmax())
        rows.append(
            SpatialObject(
                None,
                kind,
                float(r[0]) * profile.width,
                float(r[1]) * profile.height,
                profile.radii[kind],
                *(
                    float(r[j]) * velocity if valid is None or valid[i, j] else None
                    for j in (2, 3)
                ),
                confidence=None if conf is None else float(conf[i]),
            )
        )
    g = np.asarray(ob.get("global", ob.get("globals", ob.get("global_features"))))
    gv = ob.get("global_valid")

    def preview(start):
        z = g[start : start + s]
        if gv is not None and not gv[start : start + s].all() or not z.any():
            return None
        if not np.isin(z, [0, 1]).all() or z.sum() != 1:
            if estimated:
                return None
            raise ValueError("invalid visible preview")
        return int(z.argmax())

    return SpatialObservation(
        tuple(rows),
        0.0,
        profile.width,
        0.0,
        danger_y,
        profile.radii,
        preview(0),
        preview(s),
        estimated=estimated,
        rejected=rejected,
        capacity=profile.cap,
        **context,
    )
