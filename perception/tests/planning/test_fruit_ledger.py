from types import SimpleNamespace

import numpy as np
import pytest

from planning.fruit_ledger import FruitLedger, current_type

P = SimpleNamespace(K=3, S=2)


def step(log, dropped, types, *events):
    board = np.zeros((len(types), 3))
    board[:, 2] = types
    log.step(
        dropped,
        dict(turn=log.turn + int(dropped is not None), merge_events=events),
        board,
    )


def event(tick, k):
    return dict(
        tick=tick,
        first=tick,
        second=tick + 10,
        input_type=k,
        result_type=k + 1 if k < 2 else None,
        result_id=30 + tick if k < 2 else None,
    )


def test_material_does_not_imply_a_clear_and_leftovers_do_not_reset():
    log = FruitLedger(P)
    step(log, 1, [1])
    step(log, 1, [2], event(2, 1))
    step(log, 1, [2, 1])
    step(log, 1, [2, 1, 1])
    enough = log.report(0)
    assert enough["first"]["double_units"] == {"drops": 4, "units": 8}
    assert enough["first"]["top_and_melon"]["drops"] == 3
    assert enough["min_extra_drops"] == 0 and not enough["clears"]
    step(log, 0, [2, 1, 1, 0])
    pair = event(8, 2)
    step(log, None, [0], event(7, 1), pair, pair)
    r = log.report(1)
    assert r["clears"] == [dict(drops=5, tick=8, carried_units=1)]
    assert r["first"]["two_tops"]["units"] == 9
    assert r["missing_units"] == 7 and r["min_extra_drops"] == 4
    assert r["drop_counts"] == [1, 4] and r["final_counts"] == [1, 0, 0]
    with pytest.raises(ValueError, match="unbalanced"):
        log.report(2)


def test_classic_threshold_and_illegal_observations():
    classic = SimpleNamespace(S=5, K=11)
    x = FruitLedger(classic).report(0)
    assert x["units_per_double"] == 2048 and x["min_extra_drops"] == 128
    assert (
        current_type({"global": np.array([0, 1, 0, 0, 0, 1, 0, 0, 0, 0])}, classic) == 1
    )
    with pytest.raises(ValueError, match="current fruit"):
        current_type({"global": np.zeros(10)}, classic)
    with pytest.raises(ValueError, match="inventory drift"):
        step(FruitLedger(P), 1, [0, 0])
    with pytest.raises(ValueError, match="missing merge inputs"):
        step(FruitLedger(P), 1, [2], event(1, 1))
    with pytest.raises(ValueError, match="drop type"):
        step(FruitLedger(P), 2, [2])
