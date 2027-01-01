"""Offline 64-way probes at visible and retrospectively selected decisions.

Only the visible cohort can be identified at decision time. The simulation
budget here is deliberately exhaustive and uses the archived hold unchanged.
No agent sees any diagnostic ID, future event or counterfactual state.
"""

import argparse
import base64
import csv
from pathlib import Path

from experiment_runtime.contracts import digest_obj
from experiment_runtime.studies import FOLDER
from perception.data.schemas import digest, write_json
from planning.fruit_ledger import current_type

from .drop_ancestry import trace
from .motion import act
from .selected import case
from .stage_replay import csv_rows, read

PLAN = FOLDER / "melon_boundary.json"
WIDTH = 64
FLAGS = (
    "second",
    "watermelon",
    "live",
    "safe_watermelon",
    "own_melon",
    "own_watermelon",
)


def visible(objects):
    """Public inventory only. Exclude a melon pair already formed."""
    kinds = [a[0] for a in objects]
    return kinds.count(9) == 1 and kinds.count(8) >= 2 and 10 not in kinds


def nearest(objects, xs):
    centers = [x for k, x in objects if k == 9]
    if len(centers) != 1:
        return None
    return min(range(len(xs)), key=lambda i: abs(xs[i] - centers[0]))


def public(ob, profile):
    return [
        (int(r[4:].argmax()), float(r[0]) * profile.width)
        for r in ob["objects"][ob["object_mask"]]
    ]


def step(env, action, hold):
    if hold not in (0, 28, 55):
        raise ValueError("unknown timing")
    commands = [{"drop_bin": action, "hold_ticks": 16 if hold == 55 else hold}]
    if hold == 55:
        commands.extend({"wait_ticks": t} for t in (12, 12, 15))
    events = []
    initial = env.score
    for command in commands:
        ob, _, terminal, cut, info = act(env, **command)
        if cut:
            raise ValueError("unexpected truncation")
        events.extend(info["merge_events"])
        if terminal:
            break
    if env.can_drop() == terminal or env.score - initial != sum(
        e["points"] for e in events
    ):
        raise ValueError("incomplete action interval")
    return ob, events, terminal, info


def outcome(before, after, token, events, live):
    partners, _ = trace(before, after, token, events)
    melons = sum(q["type"] == 9 for q in before)
    new = sum(e["result_type"] == 9 for e in events)
    hit = any(e["result_type"] == 10 for e in events)
    return {
        "second": melons + new >= 2,
        "watermelon": hit,
        "live": live,
        "safe_watermelon": live and hit,
        "own_melon": token + len(partners) >= 9,
        "own_watermelon": token + len(partners) >= 10,
        "points": sum(e["points"] for e in events),
    }


def encode(trials):
    if len(trials) != WIDTH:
        raise ValueError("incomplete sweep")
    masks = {}
    for k in FLAGS:
        bits = sum(int(t[k]) << i for i, t in enumerate(trials))
        masks[k] = f"{bits:016x}"
    return masks | {"points": " ".join(str(t["points"]) for t in trials)}


def probe(branch, snapshot, root, before, token, hold, index, actual, final_hash):
    trials = []
    for a in range(WIDTH):
        branch.restore(snapshot)
        if branch.state_hash() != root:
            raise ValueError("different restored state")
        _, events, terminal, _ = step(branch, a, hold)
        if a == index and (branch.state_hash() != final_hash or actual != events):
            raise ValueError("recorded branch changed on replay")
        trials.append(
            outcome(
                before, branch.frame_state()["objects"], token, events, not terminal
            )
        )
    return encode(trials)


def evaluate(env, branch, profile, original, expected, arm, seed):
    actions = list(base64.b64decode(original["actions_b64"], validate=True))
    hold = int(original["delay"])
    ob, _ = env.reset(seed)
    seen = set()
    records = []
    mass = melon_count = 0
    birth = None
    for t, a in enumerate(actions, 1):
        if not ob["action_mask"][a] or not env.can_drop() or env.is_finished():
            raise ValueError("unmatched prefix")
        token = current_type(ob, profile)
        mass += 1 << token
        possible = mass >= 1024 and "second" not in seen
        show = False
        if possible:
            objects = public(ob, profile)
            if (
                not ob["action_mask"].all()
                or sum(k == 9 for k, _ in objects) != melon_count
            ):
                raise ValueError("unexpected mask or visible inventory")
            show = "visible" not in seen and visible(objects)
            snapshot = env.snapshot("exact")
            root = env.state_hash()
            earlier = env.frame_state()["objects"]
            xs = [env.action_position(x) for x in range(WIDTH)]
            aimed = nearest(objects, xs)
        ob, events, terminal, info = step(env, a, hold)
        melon_count += sum(e["result_type"] == 9 for e in events)
        if birth is None and any(e["result_type"] == 10 for e in events):
            birth = t
        selected = melon_count >= 2 and "second" not in seen
        if selected and not possible:
            raise ValueError("impossible second melon")
        if show or selected:
            final = env.state_hash()
            mask = probe(branch, snapshot, root, earlier, token, hold, a, events, final)
            if env.state_hash() != final:
                raise ValueError("probe changed live world")
            records.append(
                {
                    "arm": arm,
                    "seed": seed,
                    "drop": t,
                    "hold": hold,
                    "root": root,
                    "action": a,
                    "near": aimed,
                    "visible_anchor": int(show),
                    "second_anchor": int(selected),
                    "token": token,
                    "mass": mass - (1 << token),
                    "melons": sum(k == 9 for k, _ in objects),
                    "pineapples": sum(k == 8 for k, _ in objects),
                    **mask,
                }
            )
            if show:
                seen.add("visible")
            if selected:
                seen.add("second")
    if (
        not terminal
        or info["termination_reason"] != "danger_line"
        or len(actions) != int(expected["drops"])
        or env.score != int(expected["score"])
        or mass != int(expected["total_mass"])
        or info["total_physics_ticks"] != int(expected["ticks"])
        or str(birth or "") != expected["first_high_stage_drop"]
        or int(expected["number_removed"])
        or melon_count != 2 * int(expected["end_10"]) + int(expected["end_9"])
    ):
        raise ValueError("different terminal ledger")
    return records


def inputs(scores, out):
    freeze = read(PLAN)
    ref = out / "stock-study.csv"
    history = read(ref.with_suffix(".json"))
    if (
        freeze["scheduler_enabled"]
        or freeze["archive"] != digest(scores)
        or freeze["stock_rows"] != digest(ref)
        or history["rows_sha256"] != digest(ref)
    ):
        raise ValueError("different study or freeze")
    with ref.open(encoding="utf8", newline="") as f:
        rows = {(r["arm"], int(r["seed"])): r for r in csv.DictReader(f)}
    original = csv_rows(scores)
    if len(original) != 1536 or rows.keys() != original.keys():
        raise ValueError("different episode set")
    sig = digest_obj([freeze, history["sources"], digest(Path(__file__))])
    return sig, original, rows, history["sources"]["profile"]


def run(folder, out, scores, start=1000, stop=1128):
    if not 1000 <= start < stop <= 1128:
        raise ValueError("outside the archived panel")
    folder.mkdir(parents=True, exist_ok=True)
    sig, original, rows, profile = inputs(scores, out)
    env, p, _ = case()
    branch, _, _ = case()
    if profile != p.config_hash or p.actions != WIDTH:
        raise ValueError("different physics")
    arms = sorted({k for k, s in original})
    if len(arms) != 12:
        raise ValueError("different study arms")
    for index, seed in enumerate(range(start, stop), 1):
        f = folder / f"{seed}.json"
        if not f.is_file():
            observations = [
                rec
                for k in arms
                for rec in evaluate(
                    env, branch, p, original[k, seed], rows[k, seed], k, seed
                )
            ]
            write_json(
                f,
                {
                    "signature": sig,
                    "seed": seed,
                    "records": observations,
                    "sha": digest_obj(observations),
                },
            )
        batch = read(f)
        if (
            batch["signature"] != sig
            or batch["seed"] != seed
            or digest_obj(batch["records"]) != batch["sha"]
        ):
            raise ValueError("different physics receipt")
        print(
            "verified", index * len(arms), (stop - start) * len(arms), seed, flush=True
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scores", type=Path)
    ap.add_argument(
        "--folder", type=Path, default=Path("runtime/spatial/melon-boundary")
    )
    ap.add_argument("--out", type=Path, default=Path("../docs/research/v01"))
    ap.add_argument("--start", type=int, default=1000)
    ap.add_argument("--stop", type=int, default=1128)
    args = ap.parse_args()
    run(args.folder, args.out, args.scores, args.start, args.stop)
