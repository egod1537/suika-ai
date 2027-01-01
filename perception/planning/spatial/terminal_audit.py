"""Separate a terminal choice from an exhausted first move under a fixed hold.

Condition on the original final observation only. Counts are per board, never
an estimate of full-game rescue rates. Short-wait survival means one decision
is legal. It does not establish a surviving second move.
"""

import argparse
import base64
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from perception.data.schemas import digest, write_json

from .stage_replay import csv_rows

WAITS = (0, 16, 28, 55)
FIELDS = ("original", "plain16", "reserve16")
REASONS = ("none", "proposal", "forecast", "cutoff", "selected_other")


def read_records(path):
    result = {}
    with path.open(encoding="utf8", newline="") as src:
        for r in csv.DictReader(src):
            item = {
                k: float(v) if k in ("predicted_value", "max_speed") else int(v)
                for k, v in r.items()
            }
            key = (item["seed"], item["trial_action"])
            if key in result or not np.isfinite(list(item.values())).all():
                raise ValueError("invalid or duplicate terminal trial")
            result[key] = item
    return result


def forecast(group):
    allowed = sorted(
        (q for q in group if q["original"]),
        key=lambda q: (-q["predicted_value"], q["trial_action"]),
    )
    if not allowed or len({q["max_speed"] for q in group}) != 1:
        raise ValueError("missing public proposals or inconsistent speed")
    best = []
    for q in allowed:
        if len(best) == 3 or not q["predicted_live"]:
            break
        if not best or abs(q["predicted_value"] - best[-1]["predicted_value"]) >= 1e-6:
            best.append(q)
    if {q["trial_action"] for q in best} != {
        q["trial_action"] for q in group if q["expanded"]
    }:
        raise ValueError("different second-ply shortlist")
    if group[0]["final_action"] not in {q["trial_action"] for q in best or allowed[:1]}:
        raise ValueError("unavailable observed action")


def reason(group):
    viable = [q for q in group if q["live_28"]]
    if not viable:
        return "none"
    for key, label in zip(
        ("original", "predicted_live", "expanded"), REASONS[1:4], strict=True
    ):
        viable = [q for q in viable if q[key]]
        if not viable:
            return label
    return REASONS[-1]


def check(group, bins, hold):
    if (
        [q["trial_action"] for q in group] != list(range(bins))
        or any(
            len({q[k] for q in group}) != 1
            for k in ("seed", "turn", "current", "preview", "final_action")
        )
        or not 0 <= group[0]["final_action"] < bins
        or any(sum(q[k] for q in group) != 16 for k in FIELDS[1:])
    ):
        raise ValueError("different board or action budget")
    picked = group[group[0]["final_action"]]
    if picked[f"live_{hold}"]:
        raise ValueError("not the original loss")
    for row in group:
        if any(row[k] not in (0, 1) for k in (*FIELDS, *(f"live_{w}" for w in WAITS))):
            raise ValueError("invalid flag")
        for a, b in zip(WAITS, WAITS[1:]):
            if (
                row[f"live_{a}"] < row[f"live_{b}"]
                or row[f"points_{a}"] > row[f"points_{b}"]
                or not row[f"live_{a}"]
                and row[f"points_{a}"] != row[f"points_{b}"]
            ):
                raise ValueError("revival or score drift without input")
    return picked


def view(group, bins, hold):
    picked = check(group, bins, hold)
    trials = {}
    for w in WAITS:
        avail = [q for q in group if q[f"live_{w}"]]
        scores = [q[f"points_{w}"] for q in avail]
        actual = picked[f"points_{w}"]
        trials[str(w)] = dict(
            live=len(avail),
            actual_live=picked[f"live_{w}"],
            actual_points=actual,
            best=max(scores, default=None),
            preserved=int(any(s >= actual for s in scores)),
            higher=int(any(s > actual for s in scores)),
            **{k: sum(q[k] for q in avail) for k in FIELDS},
        )
    output = dict(
        seed=picked["seed"],
        turn=picked["turn"],
        action=picked["trial_action"],
        trials=trials,
    )
    if bins == 64:
        forecast(group)
        output.update(
            reason=reason(group),
            speed=picked["max_speed"],
            expected=picked["predicted_live"],
        )
    return output


def report(boards, hold):
    if not boards or len({r["seed"] for r in boards}) != len(boards):
        raise ValueError("missing or repeated games")
    stats = {}
    for w in WAITS:
        trials = [r["trials"][str(w)] for r in boards]
        stats[str(w)] = dict(
            any=sum(bool(t["live"]) for t in trials),
            slots=sum(t["live"] for t in trials),
            chosen=sum(t["actual_live"] for t in trials),
            narrow=sum(0 < t["live"] <= 3 for t in trials),
            preserved=sum(t["preserved"] for t in trials),
            higher=sum(t["higher"] for t in trials),
            plain_only=sum(bool(t["plain16"]) and not t["reserve16"] for t in trials),
            reserved_only=sum(
                bool(t["reserve16"]) and not t["plain16"] for t in trials
            ),
            **{k: sum(bool(t[k]) for t in trials) for k in FIELDS},
        )
    output = dict(
        n=len(boards),
        hold=hold,
        waits=stats,
        immediate_only=stats["0"]["any"] - stats["16"]["any"],
    )
    if hold == 28 and "reason" in boards[0]:
        output["reasons"] = dict(Counter(q["reason"] for q in boards))
        output["predicted_survival"] = sum(q["expected"] for q in boards)
        by_speed = defaultdict(Counter)
        for q in boards:
            by_speed["ge_half" if q["speed"] >= 0.5 else "below_half"].update(
                n=1,
                predicted_survival=q["expected"],
                available=int(bool(q["trials"]["28"]["live"])),
                reached=int(q["reason"] == "selected_other"),
            )
        output["speed"] = {k: dict(v) for k, v in by_speed.items()}
    return output


def archived(folder):
    scores = folder / "scores.csv"
    grid = folder / "terminal-grid.csv"
    predicted = folder / "terminal-predictions.csv"
    original = csv_rows(scores)
    trials, est = read_records(grid), read_records(predicted)
    seeds = range(1000, 1128)
    required = {(s, a) for s in seeds for a in range(64)}
    if set(trials) != required or set(est) != required:
        raise ValueError("incomplete 64-slot grid")
    confusion = Counter()
    boards = []
    for seed in seeds:
        row = original["3:w1/7/28", seed]
        moves = base64.b64decode(row["actions_b64"], validate=True)
        group = []
        for a in range(64):
            real, pred = trials[seed, a], est[seed, a]
            if (
                real["original"] != pred["original"]
                or real["turn"] != len(moves)
                or len(moves) != int(row["turns"])
                or real["final_action"] != moves[-1]
                or row["end"] != "danger_line"
                or pred["predicted_live"] not in (0, 1)
                or pred["expanded"] not in (0, 1)
            ):
                raise ValueError("different recorded final move")
            q = real | pred
            confusion[f"live_{q['live_28']}_pred_{q['predicted_live']}"] += 1
            group.append(q)
        boards.append(view(group, 64, 28))
    return dict(
        files={p.name: digest(p) for p in (scores, grid, predicted)},
        confusion=dict(confusion),
        summary=report(boards, 28),
        rows=boards,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("archive", type=Path)
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    args = ap.parse_args()
    data = archived(args.archive)
    args.folder.mkdir(exist_ok=True, parents=True)
    write_json(args.folder / "terminal-64.json", data)
    print(data["summary"], data["confusion"])


if __name__ == "__main__":
    main()
