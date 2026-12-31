import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from experiment_runtime.paths import REPO
from perception.data.schemas import digest

CONFIG = REPO / "configs/default.json"
FEATURES = ("objects", "object_mask", "global", "action_mask", "danger_timer")
SCHEMA = "public-drop-bins-v1"


def seed_for(stream, *coords):
    # Disjoint public search seeds. Never seed a planner from the real token RNG.
    msg = "|".join(map(str, (stream, *coords))).encode("ascii")
    return (
        int.from_bytes(
            hashlib.blake2b(msg, digest_size=8, person=b"merge-public-v1").digest(),
            "little",
        )
        & 0x7FFFFFFFFFFFFFFF
    )


def environment():
    from merge_sim import Simulator

    return Simulator(str(CONFIG))


class InvalidPhysics(RuntimeError):
    pass


@dataclass(frozen=True)
class Profile:
    width: float
    height: float
    hz: int
    actions: int
    cap: int
    spawn: tuple
    radii: tuple
    scores: tuple
    scale: float
    velocity: float
    max_turns: int
    config_hash: str

    @property
    def S(self):
        return len(self.spawn)

    @property
    def K(self):
        return len(self.radii)

    @staticmethod
    def of(env, path=CONFIG, *, classic=False):
        d = json.loads(Path(path).read_bytes())
        s = env.schema()
        p = Profile(
            d["board_width"],
            d["board_height"],
            d["physics_hz"],
            d["action_bins"],
            d["max_observed_objects"],
            tuple(d["spawn_distribution"]),
            tuple(t["radius"] for t in d["tokens"]),
            tuple(d["score_table"]),
            d["score_scale"],
            d["velocity_reference"],
            d["max_episode_turns"],
            digest(path),
        )
        expected = dict(
            actions=p.actions,
            max_objects=p.cap,
            spawnable_types=p.S,
            token_types=p.K,
            object_features=4 + p.K,
            global_features=2 * p.S + 3,
        )
        if (
            s != expected
            or env.physics_hz != p.hz
            or env.is_classic != classic
            or d.get("public_opening_tokens")
            or d.get("public_opening_sequence")
        ):
            raise ValueError(
                "matching public profile with stochastic previews required"
            )
        if min(p.spawn) < 0 or abs(sum(p.spawn) - 1) > 1e-6:
            raise ValueError("spawn probabilities")
        return p


def validate_observation(o, p, terminal=False):
    if set(o) != set(FEATURES):
        raise ValueError("unexpected observation fields")
    shapes = [(p.cap, 4 + p.K), (p.cap,), (2 * p.S + 3,), (p.actions,), ()]
    for k, shape in zip(FEATURES, shapes, strict=True):
        if np.shape(o[k]) != shape or not np.isfinite(o[k]).all():
            raise ValueError("invalid " + k)
    if bool(o["action_mask"].any()) == terminal:
        raise ValueError("public action mask disagrees with termination")
    if not terminal and (
        o["global"][: p.S].sum() != 1
        or o["global"][p.S : 2 * p.S].sum() != 1
        or not o["global"][-2]
    ):
        raise ValueError("not a decision state")
    if not (o["objects"][o["object_mask"], 4:].sum(1) == 1).all():
        raise ValueError("object type")
    return o


def same(a, b):
    return all(np.array_equal(a[k], b[k]) for k in FEATURES)


def step(env, a):
    ob, reward, terminal, truncated, info = env.step(int(a))
    if info["error"]:
        raise InvalidPhysics(str(info["termination_reason"]))
    return ob, int(reward), bool(terminal), bool(truncated), info


def public_board(ob, profile):
    rows = ob["objects"][ob["object_mask"]]
    return dict(
        objects=[
            [
                round(float(r[0]), 5),
                round(float(r[1]), 5),
                int(r[4:].argmax()),
                round(float(r[2]), 4),
                round(float(r[3]), 4),
            ]
            for r in rows
        ],
        current=int(ob["global"][: profile.S].argmax()),
        next=int(ob["global"][profile.S : profile.S * 2].argmax()),
        danger=float(ob["danger_timer"]),
        width=profile.width,
        height=profile.height,
        radii=profile.radii,
    )


def candidates(env, ob, p, count=None):
    """Public geometric prior. Prefer equal-type contact, then low landings."""
    legal = np.flatnonzero(ob["action_mask"])
    if not len(legal):
        raise ValueError("all illegal")
    kind = int(ob["global"][: p.S].argmax())
    radius = p.radii[kind]
    pos = np.linspace(
        env.action_position(0), env.action_position(p.actions - 1), p.actions
    )[legal]
    rows = ob["objects"][ob["object_mask"]]
    if len(rows):
        types = rows[:, 4:].argmax(1)
        diff = (np.asarray(p.radii)[types, None] + radius) ** 2 - (
            pos[None, :] - rows[:, 0:1] * p.width
        ) ** 2
        heights = np.where(
            diff >= 0, rows[:, 1:2] * p.height + np.sqrt(np.maximum(0, diff)), -1
        )
        top = heights.argmax(0)
        h = heights[top, np.arange(len(legal))]
        match = (types[top] == kind) & (h > radius)
        value = match * (p.scores[kind] + 1) - np.maximum(radius, h) / p.height * 3
        value += np.where(match, -np.abs(rows[top, 0] * p.width - pos) * 0.2, 0.0)
    else:
        value = np.zeros(len(pos))
    value -= np.abs(pos - p.width * 0.5) * 1e-6
    ranking = legal[np.argsort(-value, kind="stable")].tolist()
    if count is None or count >= len(ranking):
        return ranking
    # Maximise spatial coverage, maintaining the ordering inside each neighbourhood.
    out = []
    for gap in (p.actions / count * 0.65, 1):
        for a in ranking:
            if all(abs(a - b) >= gap for b in out):
                out.append(a)
                if len(out) >= count:
                    return out
    return out


def leaf(ob, p):
    # Score-unit estimate is kept out of rewards and G_t.
    rows = ob["objects"][ob["object_mask"]]
    if not len(rows):
        return 0.0
    height = float(rows[:, 1].max())
    return -p.scale * (2 * height + float(ob["danger_timer"]) * 3 + len(rows) * 0.05)
