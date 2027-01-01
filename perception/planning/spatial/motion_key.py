"""Optional landing deduplication with visible linear velocities only."""

from math import hypot

PROJECTION = 0.08
MIN_SPEED = 0.5
MODES = ("position", "projected", "selective")


def objects(ob, p):
    return [
        (
            int(r[4:].argmax()),
            float(r[0]) * p.width,
            float(r[1]) * p.height,
            float(r[2]) * p.velocity,
            float(r[3]) * p.velocity,
        )
        for r in ob["objects"][ob["object_mask"]]
    ]


def keys(rows, p, danger, mode):
    if mode not in MODES:
        raise ValueError("unknown deduplication mode")
    unit = min(p.radii) / 5

    def stamp(project):
        out = []
        for k, x, y, vx, vy in rows:
            active = (
                mode == "projected"
                or hypot(vx, vy) >= MIN_SPEED
                or y + p.radii[k] >= danger - min(p.radii)
            )
            dt = PROJECTION if project and active else 0.0
            out.append((k, round((x + dt * vx) / unit), round((y + dt * vy) / unit)))
        return tuple(sorted(out))

    base = stamp(False)
    return base if mode == "position" else (base, stamp(True))


def landing_key(ob, p, danger, mode="projected"):
    return keys(objects(ob, p), p, danger, mode)
