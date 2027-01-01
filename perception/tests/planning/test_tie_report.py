"""Protect the all-assigned primary denominator, including early losses."""

import pytest

from planning.spatial import tie_report as tr


def synthetic(i):
    turn = tr.TURNS[i % len(tr.TURNS)]
    before = [8] * (turn - 1)
    sample = {"index": i, "seed": i + 1000, "turn": turn, "arms": {}}

    def arm(actions, points):
        return {
            "actions": actions,
            "drops": len(actions),
            "prior": 60,
            "raw": points,
            "alive20": int(len(actions) >= turn + 20),
            "score": 60 + points[-1],
            "watermelon": 0,
            "clear": 0,
        }

    if i % 4 == 3:
        sample["arms"]["unchanged"] = arm(before, [0, 0, 0, 0])
        return tr.row(dict(**sample, root=None))
    plans = {"unchanged": [4], "live": [4], "tie": [9], "next": [9], "commit": [9, 7]}
    if i % 4 == 1:
        plans.update(tie=[4], commit=[4])
    for k, plan in plans.items():
        bonus = 3 if plan[0] == 9 else 0
        extra = 2 if len(plan) == 2 else 0
        actions = before + plan + [0] * (22 - len(plan))
        sample["arms"][k] = arm(actions, [1, 1 + extra, 5, 8 + bonus + extra])
    return tr.row(dict(**sample, root="r", plans=plans, stats={"calls": 64}, preview=1))


@pytest.fixture()
def panel(monkeypatch):
    monkeypatch.setattr(tr, "N", 8)
    return [synthetic(i) for i in range(8)], list(range(1000, 1008))


def test_keep_early_losses_and_unchanged_ties(panel):
    rows, seeds = panel
    q = tr.report(rows, seeds)
    assert (q["assigned"], q["reached"], q["changed"]) == (8, 6, 4)
    assert q["primary"]["delta"] == 1.5
    assert q["primary"]["n_games"] == 8
    assert q["primary"]["draws"] == 10000
    assert q["overall"]["tie-live"]["points_1"]["delta"] == 0
    assert q["tie_cases"]["tie-live"]["points_20"]["delta"] == 3
    assert q["overall"]["commit-tie"]["points_20"]["delta"] == 1
    assert q["second_matches"] == 0
    assert q["by_turn"]["160"]["reached"] == 0
    assert q["by_turn"]["160"]["paired"]["score"]["ties"] == 2
    assert q["by_turn"]["80"]["changed"] == 0
    assert q["mean_calls_when_reached"] == 64
    assert rows[3]["tie_a"] is None and rows[3]["unchanged_score"] == 60


def test_require_full_unique_prespecified_seed_set(panel):
    rows, seeds = panel
    for subset, ids in (
        (rows[:-1], seeds),
        (rows, seeds[::-1]),
        (rows, seeds[:-1] + seeds[:1]),
        (rows[:3] + rows[4:] + rows[3:4], seeds),
    ):
        with pytest.raises(ValueError):
            tr.report(subset, ids)


@pytest.mark.parametrize(
    "i,update",
    [
        (0, {"turn": 80}),
        (0, {"changed_tie": 0}),
        (0, {"tie_points_1": 5}),
        (0, {"next_a": 4}),
        (0, {"next_score": 85}),
        (0, {"tie_alive20": 0}),
        (0, {"commit_b": None}),
        (0, {"next_b": 512}),
        (0, {"live_points_5": 40}),
        (0, {"preview": 5}),
        (0, {"calls": 65}),
        (1, {"commit_b": 7}),
        (3, {"calls": 64}),
        (3, {"live_points_20": 1}),
        (3, {"unchanged_drops": 160}),
    ],
)
def test_reject_changed_decision_or_outcome(panel, i, update):
    rows, seeds = panel
    rows[i].update(update)
    with pytest.raises(ValueError):
        tr.validate(rows, seeds)


def test_public_panel_rebuilds_from_all_assigned_starts():
    import csv
    import json
    from pathlib import Path

    from experiment_runtime.contracts import digest_obj
    from perception.data.schemas import digest
    from planning.state import seed_for

    folder = Path(__file__).resolve().parents[3] / "docs/research/v01"
    dest = folder / "next-ties.csv"
    data = json.loads(dest.with_suffix(".json").read_bytes())
    cfg = tr.read(tr.PLAN)
    assert digest(dest) == data["rows_sha256"]
    assert digest_obj(cfg) == data["config"]
    assert cfg["reference_rows_sha256"] == digest(folder / "next-controls.csv")
    with dest.open(encoding="utf8", newline="") as f:
        rows = [
            {k: int(v) if v else None for k, v in r.items()} for r in csv.DictReader(f)
        ]
    assert len(rows) == tr.N == cfg["games"]
    seeds = [seed_for(cfg["seed_domain"], i) for i in range(tr.N)]
    tr.validate(rows, seeds)
    assert data["reached"] == sum(r["reached"] for r in rows)
    assert data["changed"] == sum(r["changed_tie"] for r in rows)
    assert data["earlier_losses"] == len(rows) - data["reached"]
    a, b = [[r[k + "_points_20"] for r in rows] for k in ("live", "tie")]
    assert (
        data["primary"] == data["overall"]["tie-live"]["points_20"] == tr.paired(a, b)
    )
    assert data["positive"] == (data["primary"]["ci"][0] > 0)
    for x, y in tr.PAIRS:
        for metric in tr.METRICS:
            estimate = data["overall"][y + "-" + x][metric]
            diffs = [r[y + "_" + metric] - r[x + "_" + metric] for r in rows]
            assert estimate["delta"] == sum(diffs) / len(diffs)
            assert estimate["n_games"] == tr.N
            assert estimate["ties"] == diffs.count(0)
            assert estimate["wins"] == sum(v > 0 for v in diffs)
