"""Rebuild paired score and survival figures on public data without a runtime."""

import csv
import json
import shutil
from pathlib import Path
from xml.etree import ElementTree

import pytest

from planning.long_horizon.panel_audit import (
    CLEAN,
    arms,
    audit,
    check_arm,
    reconstruct,
    unpack,
)
from planning.long_horizon.panel_figures import chart_steps, label, publish, survival_at

PUBLIC = Path(__file__).resolve().parents[3] / "docs/research/v01"


def fixture():
    d = json.loads((PUBLIC / "fresh-p3.json").read_bytes())
    with (PUBLIC / "fresh-p3-games.csv").open(newline="", encoding="utf8") as fh:
        return d, list(csv.DictReader(fh))


def test_distinguish_warm_b_and_spatial_b4():
    assert label("b4-a4") == "P4 B − P4 A"
    assert label("b4-b1-5") == "B4 − B1"
    assert arms("b4-b1-5") == ("b1-5", "b4-5")
    assert arms("d4-a3") == ("a3", "d4")
    assert arms("a4-s0") == ("s0", "a4")


def test_steps_end_at_last_observation():
    curve = [
        [0, 1.0, 3, 0, 0],
        [1, 1.0, 3, 0, 1],
        [8, 0.5, 2, 1, 0],
        [12, 0.5, 1, 0, 1],
    ]
    assert chart_steps(curve)[-3:] == [(8, 0.5), (12, 0.5), (12, 0.5)]
    assert survival_at(curve, 7) == 1.0
    assert survival_at(curve, 8) == 0.5
    assert survival_at(curve, 13) is None
    with pytest.raises(ValueError):
        chart_steps(curve + [[13, 0.6, 1, 0, 1]])


def test_wilson_roundoff_only_at_probability_precision():
    data, rows = fixture()
    group = reconstruct(data, rows)["a3"]
    arm = data["arms"]["a3"]
    for endpoint in (0.024970244368076582, 0.024970244368076586):
        arm["overall"]["first_ci"] = [0.0, endpoint]
        check_arm(group, arm)
    for interval in ([0.0], [0.0, endpoint + 1e-12], [-1e-17, endpoint]):
        arm["overall"]["first_ci"] = interval
        with pytest.raises(ValueError, match="first_ci"):
            check_arm(group, arm)
    arm["overall"]["first_ci"] = [0.0, endpoint]
    arm["overall"]["first_n"] += 1
    with pytest.raises(ValueError, match="first_n"):
        check_arm(group, arm)


def test_changed_pairing_and_invalid_survival_orders():
    d, rows = fixture()
    assert len(reconstruct(d, rows)) == 5
    for patch in ({"seed": "123"}, {"job": "other"}, {"episode": "2"}):
        with pytest.raises(ValueError, match="mismatched"):
            reconstruct(d, [rows[0] | patch, *rows[1:]])
    with pytest.raises(ValueError, match="count"):
        reconstruct(d, rows[:-1])
    for patch in (
        {"W_held": "2", "W_eligible": "9"},
        {"W_eligible": "11", "W_ready": ""},
        {"live_mass": "99999"},
        {"search_calls": "1"},
    ):
        with pytest.raises(ValueError):
            unpack(rows[0] | patch)
    d["pairs"]["b3-a3"]["effects"]["score"]["low"] = -99
    with pytest.raises(ValueError, match="paired"):
        audit("fresh-p3", d, rows)


@pytest.mark.parametrize(
    "name", [k for k in CLEAN if (PUBLIC / (k + ".json")).is_file()]
)
def test_export_numeric_results_and_diagrams(tmp_path, name):
    for suffix in (".json", "-games.csv"):
        shutil.copyfile(PUBLIC / (name + suffix), tmp_path / (name + suffix))
    publish(tmp_path, name)
    output = [
        p
        for p in tmp_path.iterdir()
        if p.suffix == ".svg" or p.name.endswith("-contrasts.csv")
    ]
    assert len(output) == (5 if name == "locked" else 3)
    for p in output:
        assert p.read_bytes() == (PUBLIC / p.name).read_bytes()
        if p.suffix == ".svg":
            doc = ElementTree.parse(p)
            assert doc.getroot().get("role") == "img"
            assert len(doc.findall(".//{*}text")) > 10
