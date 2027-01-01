"""Dense selected NEXT tables are fully enumerable but their child counts are dependent."""

import json
from pathlib import Path

import pytest

from planning.spatial.study_tables import METHODS, assess, expand

ROOT = Path(__file__).resolve().parents[3] / "docs/research/v01"


def test_negative_one_is_loss_and_zero_is_a_surviving_score():
    grid = expand(
        [(0, 29, -1), (30, 49, 0), (50, 211, -1), (212, 229, 10), (230, 511, -1)]
    )
    assert assess(grid, range(12)) == (0, -1)
    assert assess(grid, range(30, 42)) == (12, 0)
    assert assess(grid, [*range(11), 220]) == (1, 10)
    with pytest.raises(ValueError):
        assess(grid, [30] * 12)
    for rows in [
        [(0, 500, 0)],
        [(0, 1, 1), (1, 511, 2)],
        [(0, 511, -2)],
        [(1, 511, 1)],
    ]:
        with pytest.raises(ValueError):
            expand(rows)


def test_public_diagnostics_join_on_both_board_and_first_action():
    d = json.loads((ROOT / "study-next.json").read_bytes())
    quick = d["timing"]
    assert (quick["any_witness"], quick["fixed"], quick["extra"]) == (
        49,
        46,
        [1015, 1019, 1049],
    )
    assert (
        sum(x["eligible"] for x in quick["stages"].values()) * 64
        == quick["trials"]
        == 7744
    )
    instant = quick["stages"]["0"]
    assert instant["eligible"] == 110 and instant["outcomes"]["0"]["boards"] == 71
    assert instant["outcomes"]["28"]["boards"] == 12
    assert instant["outcomes"]["55"]["boards"] == 12
    dense = d["dense"]
    assert (
        len({(r["board"], r["first"]) for r in dense["rows"]})
        == dense["feasible"]
        == 128
    )
    assert dense["full_trials"] == dense["feasible"] * 512
    for key, count, root_wins in zip(
        METHODS, [110, 111, 113, 109], [7, 8, 7, 6], strict=True
    ):
        m = dense["methods"][key]
        assert (
            sum(r["methods"][key]["best"] == r["best"] for r in dense["rows"])
            == m["exact"]
            == count
        )
        assert (
            sum(
                m["best_by_root"][b] == v for b, v in dense["full_best_by_root"].items()
            )
            == root_wins
        )
        assert m["best_by_root"]["141"] == 0
    assert dense["full_best_by_root"]["141"] == 28
    assert [dense["rounded_uniform"][k]["exact"] for k in ("12", "41", "64")] == [
        111,
        114,
        116,
    ]
    assert all(
        dense["rounded_uniform"][k]["roots_exact"] == 8 for k in ("12", "41", "64")
    )
