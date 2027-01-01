"""Check the 64-bin two-drop loss ledger and replay the witnesses from reset.

The priority of the first witness is part of this diagnostic. A non-anchor is
not evidence that it was never tried. Once a witness is found the remaining
positions are unknown. Only the two recorded action coordinates are forced.
"""

import argparse
import base64
import csv
from collections import Counter, defaultdict
from pathlib import Path

from perception.data.schemas import digest, write_json

from .motion import act
from .selected import case, speed
from .stage_replay import csv_rows
from .terminal_audit import archived, read_records


def order():
    # C++ rounds the half steps upwards. The rest bisect the widest gap.
    a = [(63 * i + 3) // 6 for i in range(7)]
    while len(a) < 64:
        a.append(max(range(64), key=lambda x: min(abs(x - y) for y in a)))
    return a


REPLIES = order()


def classify(choices, attempts):
    valid = sorted(
        (q for q in choices if q["live_28"]),
        key=lambda q: (
            -q["expanded"],
            -q["original"],
            -q["reserve16"],
            -q["predicted_value"],
            q["trial_action"],
        ),
    )
    if not valid and not attempts:
        return dict(result="no_first", first_live=0, second_trials=0)
    if not attempts or len(attempts) > len(valid):
        raise ValueError("incomplete witness search")
    trials = 0
    for i, item in enumerate(attempts):
        a, b, count = (
            item[k] for k in ("trial_action", "live_second", "second_trials")
        )
        q = valid[i]
        if a != q["trial_action"] or not 1 <= count <= 64:
            raise ValueError("changed first priority or second count")
        trials += count
        if b == -1:
            if count != 64 or item["two_points"] != -1:
                raise ValueError("partial failure")
            continue
        if (
            b != REPLIES[count - 1]
            or i + 1 != len(attempts)
            or item["two_points"] < q["points_28"]
        ):
            raise ValueError("invalid witness")
        return dict(
            result="expanded"
            if q["expanded"]
            else "unexpanded"
            if q["original"]
            else "missing",
            first_live=len(valid),
            second_trials=trials,
            first=a,
            second=b,
            anchor=b in REPLIES[:7],
            known_searched_pair=bool(q["expanded"] and b in REPLIES[:7]),
            forecast_first=bool(q["predicted_live"]),
            predicted_gain=q["predicted_points"],
            first_gain=q["points_28"],
            pair_gain=item["two_points"],
        )
    if len(valid) != len(attempts):
        raise ValueError("unchecked live first action")
    return dict(result="no_second", first_live=len(valid), second_trials=trials)


def prefix(seed, record):
    env, p, _ = case()
    actions = base64.b64decode(record["actions_b64"], validate=True)
    if (
        seed != int(record["seed"])
        or len(actions) != int(record["turns"])
        or int(record["delay"]) != 28
    ):
        raise ValueError("different trace")
    ob, _ = env.reset(seed)
    for a in actions[:-1]:
        ob, _, term, cut, info = act(env, drop_bin=a, hold_ticks=28)
        if term or cut:
            raise ValueError("premature loss")
    return env, p, ob, actions[-1]


def witness(seed, record, q, sample):
    env, p, ob, a = prefix(seed, record)
    f = env.frame_state()
    if (
        a != q["final_action"]
        or f["current_token"] != q["current"]
        or f["next_token"] != q["preview"]
        or f["turn"] + 1 != q["turn"]
        or abs(speed(ob, p) - q["max_speed"]) > 2e-5
        or env.score + q["points_28"] != int(record["score"])
    ):
        raise ValueError("different pre-terminal board")
    ticks = f["total_ticks"]
    before = env.score
    child, gain, term, cut, info = act(env, drop_bin=sample["first"], hold_ticks=28)
    if (
        term
        or cut
        or gain != sample["first_gain"]
        or env.frame_state()["current_token"] != q["preview"]
    ):
        raise ValueError("failed recorded first move")
    leaf, second, term, cut, post = act(env, drop_bin=sample["second"], hold_ticks=28)
    if (
        term
        or cut
        or gain + second != sample["pair_gain"]
        or env.score != before + sample["pair_gain"]
        or post["turn"] != q["turn"] + 1
    ):
        raise ValueError("failed recorded second move")
    result = dict(
        replayed=True,
        ticks=post["total_physics_ticks"] - ticks,
        child_speed=speed(child, p),
        leaf_speed=speed(leaf, p),
        score=env.score,
        pair_vs_actual=env.score - int(record["score"]),
    )
    # Additional waiting is descriptive. It never contributes to witness selection.
    for _ in range(55 - 28):
        if env.is_finished():
            break
        env.tick()
    if env.last_result()[4]["error"] or env.is_truncated():
        raise ValueError("additional waiting failed")
    return result | dict(also_live_55=not env.is_finished())


def summarize(rows):
    wins = [r for r in rows if "second" in r]
    known = [r for r in wins if r["known_searched_pair"]]
    summary = dict(
        games=len(rows),
        results=dict(Counter(q["result"] for q in rows)),
        second_trials=sum(q["second_trials"] for q in rows),
        failed_second_trials=sum(
            q["second_trials"] for q in rows if q["result"] == "no_second"
        ),
        witnesses=len(wins),
        replayed=sum(q.get("replayed", False) for q in wins),
        anchor=sum(q["anchor"] for q in wins),
        known_pairs=len(known),
        **{
            k: dict(
                n=len(g),
                first_predicted_dead=sum(not q["forecast_first"] for q in g),
                gain_mismatch=sum(q["predicted_gain"] != q["first_gain"] for q in g),
                observed_predicted_live=sum(q["original_predicted_live"] for q in g),
                also_live_55=sum(q["also_live_55"] for q in g),
                lower_gain_than_loss=sum(q["pair_vs_actual"] < 0 for q in g),
            )
            for k, g in (("all_witnesses", wins), ("searched", known))
            if g and all(q.get("replayed") for q in g)
        },
    )
    return summary


def run(folder, *, replay=True):
    audit = archived(folder)
    path = folder / "terminal-replies.csv"
    history = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as src:
        for row in csv.DictReader(src):
            sample = {k: int(v) for k, v in row.items()}
            history[sample["seed"]].append(sample)
    actual = read_records(folder / "terminal-grid.csv")
    forecast = read_records(folder / "terminal-predictions.csv")
    scores = csv_rows(folder / "scores.csv")
    results = []
    for board in audit["rows"]:
        seed = board["seed"]
        options = [actual[seed, a] | forecast[seed, a] for a in range(64)]
        picked = options[board["action"]]
        result = classify(options, history.pop(seed, []))
        if replay and "second" in result:
            result.update(witness(seed, scores["3:w1/7/28", seed], picked, result))
        results.append(
            dict(
                seed=seed,
                turn=board["turn"],
                observed=board["action"],
                original_predicted_live=bool(board["expected"]),
                original_speed=board["speed"],
                **result,
            )
        )
        if len(results) % 16 == 0:
            print(len(results), len(audit["rows"]), flush=True)
    if history:
        raise ValueError("unknown seeds")
    return dict(
        files=audit["files"] | {path.name: digest(path)},
        rows=results,
        summary=summarize(results),
        reply_priority=REPLIES,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("archive", type=Path)
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    report = run(args.archive, replay=not args.check_only)
    if not args.check_only:
        write_json(args.folder / "terminal-pairs.json", report)
    print(report["summary"])


if __name__ == "__main__":
    main()
