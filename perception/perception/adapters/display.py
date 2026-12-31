"""Asset-free instrument display for passive simulator observations.

The camera is aligned with the policy origin of each rigid body. It draws the
nominal radius there, not a collider offset, preview, contact or merge effect.
"""

from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..contracts import Profile

RENDERER = "instrument-1"
CANVAS = (12, 20, 34)
PANEL = (29, 43, 62)
BOARD = (25, 37, 54)
INK = (237, 246, 253)
MUTED = (135, 163, 188)
STATUS = {"READY": (88, 224, 177), "SETTLING": (250, 188, 75), "ENDED": (252, 101, 116)}
PALETTE = (
    (255, 103, 100),
    (63, 211, 228),
    (255, 207, 65),
    (177, 129, 255),
    (117, 225, 109),
    (247, 134, 207),
    (74, 139, 245),
    (255, 151, 58),
    (47, 181, 135),
    (208, 226, 248),
    (194, 88, 124),
)


def profile_from_env(env, config, layout):
    schema, state = env.schema(), env.frame_state()
    k, s = schema["token_types"], schema["spawnable_types"]
    expected = dict(
        max_objects=config["max_observed_objects"],
        object_features=k + 4,
        global_features=2 * s + 3,
        actions=config["action_bins"],
        token_types=len(config["tokens"]),
        spawnable_types=len(config["spawn_distribution"]),
    )
    if schema != expected or k > len(PALETTE) or schema["max_objects"] > 255:
        raise ValueError(f"unsupported simulator schema {schema}, expected {expected}")
    if env.physics_hz != config["physics_hz"] or not np.allclose(
        [state["board_width"], state["board_height"], *state["radii"]],
        [
            config["board_width"],
            config["board_height"],
            *(t["radius"] for t in config["tokens"]),
        ],
    ):
        raise ValueError("configuration differs from live simulation")
    w, h = layout["viewport"]

    def normalized(box):
        return tuple(x / n for x, n in zip(box, (w, h, w, h)))

    l, t, r, b = layout["board_bounds"]
    width, height = state["board_width"], state["board_height"]
    scale = min((r - l) / width, (b - t) / height)
    bw, bh = round(scale * width), round(scale * height)
    x, y = (l + r - bw) // 2, (t + b - bh) // 2
    board = (x, y, x + bw, y + bh)
    rects = [layout[key] for key in ("current", "next", "score", "state")]
    for i, (a, b, c, d) in enumerate(rects):
        if any(
            max(a, l) < min(c, r) and max(b, t) < min(d, u)
            for l, t, r, u in [board, *rects[:i]]
        ):
            raise ValueError("overlapping display regions")
    return Profile(
        profile_id=f"{RENDERER}-{env.config_hash}",
        width=width,
        height=height,
        types=k,
        spawnable=s,
        type_ids=tuple(range(k)),
        radii=tuple(state["radii"]),
        viewport=(w, h),
        board=normalized(board),
        ui=tuple(map(normalized, rects)),
        hz=env.physics_hz,
        cooldown=round(config["minimum_drop_interval"] * env.physics_hz),
        danger_y=state["danger_line"],
        policy_version="merge-4",
        action_bins=schema["actions"],
        max_objects=schema["max_objects"],
        velocity_reference=config["velocity_reference"],
        dpr=layout["dpr"],
        config_hash=env.config_hash,
    )


@lru_cache(maxsize=16)
def font(size):
    return ImageFont.load_default(size=size)


def score_text(draw, rect, score):
    x, y, r, b = rect
    digits = str(score)
    if not 0 <= score < 1000000:
        raise ValueError("display score overflow")
    for j, number in enumerate(digits.rjust(6)):
        draw.text(
            (x + (j + 0.5) * (r - x) / 6, (b + y) / 2),
            number,
            font=font(round((b - y) * 0.76)),
            fill=INK,
            anchor="mm",
        )


def circle(draw, cx, cy, r, token):
    draw.ellipse(
        (cx - r, cy - r, cx + r, cy + r), fill=PALETTE[token], outline=CANVAS, width=2
    )


@lru_cache(maxsize=256)
def disc_area(radius):
    size = 2 * radius + 1
    mask = Image.new("L", (size, size))
    ImageDraw.Draw(mask).ellipse((0, 0, size - 1, size - 1), fill=1)
    return mask.histogram()[1]


class Display:
    """Rendering takes a detached public frame, never a simulation or RNG."""

    def __init__(self, profile):
        self.profile = profile
        self.ui = [profile.rect(roi) for roi in profile.ui]
        self.base = Image.new("RGB", profile.viewport, CANVAS)
        draw = ImageDraw.Draw(self.base)
        l, t, r, b = profile.rect(profile.board)
        self.origin = (l, t)
        self.size = (r - l, b - t)
        draw.rectangle((l - 2, t - 2, r + 1, b + 1), outline=MUTED, width=2)
        for name, rect in zip(
            ("CURRENT   /   POSITION", "NEXT", "SCORE", "STATUS"), self.ui
        ):
            x, y, r, b = rect
            draw.text((x, y - 24), name, font=font(22), fill=MUTED, anchor="ls")
            draw.rectangle((x, y, r - 1, b - 1), fill=PANEL)
        draw.text(
            (self.ui[0][0], 102), "Motion lab", font=font(50), fill=INK, anchor="lt"
        )
        draw.text(
            (self.ui[0][0], 177),
            "Observation monitor",
            font=font(24),
            fill=MUTED,
            anchor="lt",
        )

    def render(self, state, *, visibility=True):
        p = self.profile
        w, h = self.size
        board = Image.new("RGB", self.size, BOARD)
        owners = Image.new("L", self.size) if visibility else None
        ink = ImageDraw.Draw(board)
        ids = ImageDraw.Draw(owners) if visibility else None
        areas = []
        for i, obj in enumerate(state["objects"], 1):
            x = round(obj["x"] / p.width * w - 0.5)
            y = round((1 - obj["y"] / p.height) * h - 0.5)
            k = obj["type"]
            radius = round(p.radii[k] * w / p.width)
            circle(ink, x, y, radius, k)
            if visibility:
                ids.ellipse((x - radius, y - radius, x + radius, y + radius), fill=i)
                areas.append(disc_area(radius))
        # Count clipped and covered pixels after z compositing. The mask never enters RGB.
        hist = owners.histogram() if visibility else None
        visible = [hist[i] / area for i, area in enumerate(areas, 1)]
        image = self.base.copy()
        image.paste(board, self.origin)
        draw = ImageDraw.Draw(image)
        for rect, token in zip(self.ui, (state["current_token"], state["next_token"])):
            x, y, r, b = rect
            if token is not None:
                circle(
                    draw,
                    (x + r) // 2,
                    y + 80 if rect == self.ui[0] else (b + y) // 2,
                    56,
                    token,
                )
        x, y, r, b = self.ui[0]
        draw.line((x + 12, b - 26, r - 12, b - 26), fill=MUTED, width=4)
        pos = round(x + 12 + (r - x - 24) * state["drop_x"] / p.width)
        draw.rectangle((pos - 5, b - 39, pos + 5, b - 13), fill=INK)
        score_text(draw, self.ui[2], state["score"])
        x, y, r, b = self.ui[3]
        status = (
            "ENDED"
            if state["termination_reason"]
            else ("READY" if state["can_drop"] else "SETTLING")
        )
        cy = (b + y) // 2
        draw.ellipse((x + 36, cy - 15, x + 66, cy + 15), fill=STATUS[status])
        draw.text((x + 92, cy), status, font=font(40), fill=INK, anchor="lm")
        return np.asarray(image), visible
