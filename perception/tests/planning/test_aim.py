"""VX01 uses the next larger tier on the board and never needs hidden state."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from experiment_runtime.contracts import digest_obj
from planning.spatial.aim import PLAN, aim, check_triplet, summary
from planning.spatial.aim_bench import coverage
from planning.spatial.interval_proposals import surface

XS = np.linspace(0.444, 5.604, 512)
RADII = [0.23, 0.3, 0.42, 0.48, 0.6, 0.79, 0.9, 1.1, 1.25, 1.52, 1.78]


def call(rows):
    return aim(np.arange(512), XS, 1, rows, RADII)


def test_mirrored_aim_stays_on_same_fruit_and_keeps_center():
    assert json.loads(PLAN.read_bytes())["scheduler_enabled"] is False
    scene = [(2.1, 5.2, 1), (2.9, 5.2, 2)]
    r = call(scene)
    assert r == call(scene[::-1])
    mirror = call([(XS[0] + XS[-1] - x, y, k) for x, y, k in scene])
    assert mirror["sign"] == -1 and r["sign"] == 1
    assert mirror["positions"] == {k: 511 - v for k, v in r["positions"].items()}
    assert r["reason"] == "replaced"
    ids = surface(XS, 1, RADII, scene)[0]
    assert {ids[j] for j in r["positions"].values()} == {0}
    assert set(r["alternative"]) - set(r["control"]) == {r["positions"]["toward"]}
    assert r["control"][:8] == r["alternative"][:8]
    assert r["positions"]["center"] in set(r["control"]) & set(r["alternative"])
    assert [round(v, 5) for v in r["relative"].values()] == sorted(
        round(v, 5) for v in r["relative"].values()
    )
    assert (XS[1] - XS[0]) * r["offset"] <= RADII[1]


def test_no_target_or_already_present_and_gap_ordering():
    assert call([]) is None and call([(2, 4, 1), (3, 4, 3)]) is None
    r = call([(2.5, 5.2, 1), (3.3, 5.2, 2)])
    assert r["reason"] == "present" and r["control"] == r["alternative"]
    r = call([(1.7, 5, 2), (2.6, 5, 1), (3.4, 5, 2)])
    assert r["other"] == (3.4, 5, 2) and r["gap"] == pytest.approx(0.08)


def test_mirrored_results_require_same_board_and_both_exact_partners():
    r = call([(2.1, 5.2, 1), (2.9, 5.2, 2)])
    r.update(
        turn=141,
        trials={
            k: dict(
                action=a,
                first_target=1,
                second_target=int(k == "toward"),
                score=10,
                chain_score=10,
                chain=2,
                dead=0,
            )
            for k, a in r["positions"].items()
        },
    )
    assert summary([r])["toward_minus"]["center"]["second_target"]["delta"] == 1
    r["gains"] = {str(a): 0 for a in r["control"] + r["alternative"]}
    r["gains"][str(r["positions"]["toward"])] = 5
    assert coverage([r])["best"]["alternative"] == 5
    x = deepcopy(r)
    x["trials"]["toward"]["first_target"] = 0
    with pytest.raises(ValueError):
        check_triplet(x)
    x = deepcopy(r)
    x["trials"]["away"]["action"] += 1
    with pytest.raises(ValueError):
        check_triplet(x)
    r["alternative"][0] = 511
    with pytest.raises(ValueError):
        coverage([r])


def test_vx01_release_recomputes_from_all_original_pairs():
    out = Path(__file__).resolve().parents[3] / "docs/research/v01"
    data = json.loads((out / "vx01.json").read_bytes())
    rows = json.loads((out / "vx01-rows.json").read_bytes())
    assert data["plan"] == digest_obj(json.loads(PLAN.read_bytes()))
    result = data["current"]
    assert sorted([r["episode"] for r in rows] + result["excluded"]) == list(range(128))
    assert len({r["board"] for r in rows}) == len(rows) == 127
    assert summary(rows) == result["coverage"]
    assert coverage(rows) == result["budget"]
    assert result["budget"]["best"]["paired"]["ties"] == len(rows)
    assert result["budget"]["calls_per_method"] == 16 * len(rows)
    assert data["previous"]["coverage"]["n"] == 255
