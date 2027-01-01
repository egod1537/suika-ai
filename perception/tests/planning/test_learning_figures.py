"""Use small synthetic curves to test stair steps, paired estimates and cost support."""

import copy
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from planning.long_horizon.learning_figures import (
    SEEDS,
    budget_curve,
    efficiency,
    fixed,
    load_series,
    outcomes,
    stairs,
)


def fixture():
    runs = {}
    for i, s in enumerate(SEEDS):
        for arm in "abcd":
            rows = []
            for t in range(3):
                effect = 30 * t if arm in "bc" else 0
                score = 1000 + t * 100 + effect + i
                rows.append(
                    dict(
                        epoch=t,
                        scores=np.full(20, score),
                        mean=score,
                        added_decisions=2048 * t,
                        total_decisions=2048 * t + (999424 if arm in "ab" else 0),
                        elapsed_s=t * 10 + i,
                        added_ticks=t * 200 + i,
                        top=0,
                        clear_per_1000=0,
                    )
                )
            runs[arm, s] = rows
    return runs


def test_steps_no_extrapolation_and_aligned_areas():
    assert stairs([0, 12, 15], [1, 3, 5]) == [
        (0, 1),
        (12, 1),
        (12, 3),
        (15, 3),
        (15, 5),
    ]
    with pytest.raises(ValueError, match="invalid"):
        stairs([0, 0], [1, 2])
    runs = fixture()
    eq = budget_curve(runs, "a", "b", "elapsed_s")
    assert eq["interval"] == [2, 20]
    assert eq["curves"][0][0] == 1001
    assert eq["curves"][0][-1] == pytest.approx(1101 + 100 / 3)
    assert eq["auc"][0] == pytest.approx(1051)
    runs["a", SEEDS[0]][-1]["elapsed_s"] = 1
    with pytest.raises(ValueError):
        budget_curve(runs, "a", "b", "elapsed_s")


def test_paired_figures_do_not_mix_arms_or_later_observations():
    runs = fixture()
    records = fixed(runs)
    for pair in records:
        rows = pair["observations"]
        assert [r["delta"] for r in rows] == [0, 30, 60]
        assert rows[-1]["ci"] == [60, 60]
    for body in (outcomes(records), efficiency(runs)):
        assert ET.fromstring(body).get("role") == "img"
        assert "nan" not in body and "inf" not in body
    missing = copy.deepcopy(runs)
    del missing["a", SEEDS[0]][1]
    with pytest.raises(ValueError):
        fixed(missing)
    runs["b", SEEDS[0]][0]["scores"][0] = 0
    with pytest.raises(ValueError, match="different initial"):
        fixed(runs)


def test_released_curve_uses_all_training_and_game_pairs():
    folder = Path(__file__).resolve().parents[3] / "docs/research/v01"
    runs = load_series(folder)
    assert len(runs) == 12
    blocks = fixed(runs)
    reference = json.loads((folder / "training-contrasts.json").read_bytes())
    assert [(r["base"], r["new"]) for r in blocks] == [("a", "b"), ("d", "c")]
    for released, rebuilt in zip(reference, blocks, strict=True):
        for entry, q in zip(
            released["observations"], rebuilt["observations"], strict=True
        ):
            assert q["epoch"] * 2048 == entry["added"]
            for field in (
                "delta",
                "mean",
                "median",
                "ci",
                "per_train_seed",
                "top",
                "clear",
            ):
                np.testing.assert_allclose(
                    entry[field], q[field], rtol=1e-10, atol=1e-10
                )
            assert len(q["per_train_seed"]) == 3
        assert rebuilt["observations"][0]["delta"] == 0
        assert rebuilt["observations"][-1]["epoch"] in (488, 976)
    for name, body in (
        ("training", outcomes(blocks)),
        ("training-cost", efficiency(runs)),
    ):
        assert (folder / f"{name}.svg").read_text(encoding="utf8") == body
        assert ET.fromstring(body).get("role") == "img"
