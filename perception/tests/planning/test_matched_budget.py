"""Compare real fixed-panel results on identical intervals, never best checkpoints."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from perception.data.schemas import digest
from planning.long_horizon import matched_budget as mb

BASE = Path(__file__).resolve().parents[3] / "docs/research/v01"


def obs(i, t, a, b):
    return {
        "epoch": i,
        "elapsed_s": t,
        "scores": np.array([a, b]),
        "mean": (a + b) / 2,
        "checkpoint": str(i),
    }


def test_first_and_last_observations_do_not_leak_across_time():
    a = [obs(0, 0, 1, 10), obs(1, 2, 3, 20), obs(2, 5, 50, 100)]
    b = [obs(0, 1, 4, 40), obs(1, 4, 9, 90), obs(2, 6, 250, 500)]
    result, rows = mb.matched(
        "demo", [1], {"a": [a], "b": [b]}, [("a", "b")], "elapsed_s"
    )
    assert result["range"] == [1, 5]
    assert [m["epoch"] for m in result["models"]] == [2, 1]
    assert rows[0]["max_lag"] == 1
    assert rows[0]["score_delta"] == pytest.approx((9 + 90 - 50 - 100) / 2)
    # The final observation at 5 does not affect the integral on [1,5).
    assert rows[0]["auc_base"] == pytest.approx((11 + 3 * 23) / 8)
    assert rows[0]["auc_new"] == pytest.approx((3 * 44 + 99) / 8)
    b[0]["elapsed_s"] = 3
    with pytest.raises(ValueError):
        mb.sample(b, "elapsed_s", 2, 5, {})
    status, blank = mb.matched(
        "demo", [1], {"a": [a], "b": [b[-1:]]}, [("a", "b")], "elapsed_s"
    )
    assert status["status"] == "no_common_interval" and not blank


def sample_groups(b6=5):
    groups = {}
    for stage in (3, 4):
        for seed in mb.ORDER:
            for arm in (*mb.CORE, *mb.SPATIAL):
                if arm in mb.CORE and seed not in mb.LONG:
                    continue
                if arm in mb.SPATIAL and stage == 4:
                    continue
                if arm in ("b1", "b7") and seed in mb.LONG:
                    continue
                if arm == "b6" and seed not in mb.ORDER[:b6]:
                    continue
                epochs = mb.checkpoints(
                    mb.PROTOCOL, mb.PROTOCOL["stage_epochs"][stage - 1]
                )
                warm = arm in ("a", "b")
                groups[stage, arm, seed] = [
                    {"epoch": t, "initial": (seed, warm), "scores": np.array([seed])}
                    for t in epochs
                    if stage == 3 or t > mb.PROTOCOL["stage_epochs"][2]
                ]
    return groups


@pytest.mark.parametrize("count", [3, 5])
def test_shared_baselines_and_expanded_seed_sets(count):
    groups = sample_groups(count)
    results = {
        name: (seeds, data, pairs, axes)
        for name, seeds, data, pairs, axes in mb.cohorts(groups)
    }
    assert set(results) == {"added-p3", "added-p4", "total", "spatial-3", "spatial-5"}
    signals = results["total"]
    assert signals[3] == mb.TOTAL
    assert signals[1]["b3"][0][-1]["epoch"] == 488
    assert signals[1]["c4"][0][-1]["epoch"] == 976
    assert results["spatial-3"][1]["b7"][0][0] is groups[3, "c", mb.LONG[0]][0]
    assert results["spatial-5"][1]["b1"][3][0] is groups[3, "b1", mb.ORDER[3]][0]
    assert ("b6" in results["spatial-5"][1]) == (count == 5)
    groups[3, "b1", mb.LONG[0]] = groups[3, "d", mb.LONG[0]]
    with pytest.raises(ValueError, match="duplicate"):
        list(mb.cohorts(groups))


def test_missing_or_incompatible_inputs():
    groups = sample_groups()
    groups[4, "b", mb.LONG[0]].pop(0)
    with pytest.raises(ValueError, match="missing"):
        list(mb.cohorts(groups))
    groups = sample_groups()
    groups[3, "b4", mb.LONG[0]][0]["initial"] = ("another",)
    with pytest.raises(ValueError, match="initialization"):
        list(mb.cohorts(groups))


def test_recompute_every_public_budget_and_interval():
    path = BASE / "matched-budget.csv"
    data = json.loads(path.with_suffix(".json").read_bytes())
    assert digest(path) == data["rows_sha256"]
    assert data["inputs"] == {k: digest(BASE / k) for k in mb.FILES}
    expected, values = mb.calculate(mb.load(BASE))
    with path.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(values) == len(rows)
    for ref, stored in zip(values, rows, strict=True):
        assert ref.keys() == stored.keys()
        for k, v in ref.items():
            if isinstance(v, str):
                assert stored[k] == v
            else:
                assert float(stored[k]) == pytest.approx(v, abs=1e-7)
    assert set(data["cohorts"]) == set(expected)
    for cohort, axes in expected.items():
        for axis, block in axes.items():
            actual = data["cohorts"][cohort][axis]
            assert actual["status"] == block["status"]
            if actual["status"] == "observed":
                assert actual["range"] == block["range"]
                assert [e["checkpoint"] for e in actual["models"]] == [
                    e["checkpoint"] for e in block["models"]
                ]
                for tag, c in block["pairs"].items():
                    for k in ("score", "auc"):
                        assert actual["pairs"][tag][k]["ci"] == pytest.approx(
                            c[k]["ci"], abs=1e-7
                        )
