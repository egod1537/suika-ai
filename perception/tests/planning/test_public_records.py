"""Guard the released measurements, cohort pairing and standalone diagrams."""

import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from planning.long_horizon.figures import (
    Chart,
    floor_diagram,
    intervals,
    pilot_effects,
    read_fixed,
    robustness_map,
)
from planning.long_horizon.protocol import checkpoints, read_protocol
from planning.long_horizon.public_records import export, table

ROOT = Path(__file__).resolve().parents[3] / "docs/research/v01"


def data(name):
    return json.loads((ROOT / name).read_bytes())


def check_svg(name, body):
    assert (ROOT / name).read_text(encoding="utf8") == body
    fig = ET.fromstring(body)
    assert fig.get("aria-labelledby") == "title detail"
    assert fig.get("role") == "img"
    assert set(e.tag.split("}")[-1] for e in fig.iter()) <= {
        "svg",
        "style",
        "title",
        "desc",
        "rect",
        "circle",
        "line",
        "text",
        "polyline",
    }
    for e in fig.iter():
        assert "href" not in e.attrib


def test_no_private_paths_or_unstructured_exports(tmp_path):
    p = tmp_path / "out.csv"
    with pytest.raises(ValueError, match="private"):
        export(p, dict(path="/Users/test/project"))
    with pytest.raises(ValueError, match="private"):
        export(p, "session_token")
    with pytest.raises(ValueError, match="scalar"):
        table(["a"], [dict(a=[1])])
    assert not p.exists()
    export(p, table(["a"], [dict(a="a,b")]))
    assert p.read_text(encoding="utf8") == 'a\n"a,b"\n'
    chart = Chart(440, 230, "A & B", "C < D", "A+B")
    chart.text(200, 120, "<script>")
    assert "<script>" not in chart.finish()
    ET.fromstring(chart.finish())


def test_pilot_archive_recomputes_paired_effects():
    ids, values = read_fixed(ROOT, "pilot")
    schedule = checkpoints(read_protocol(), 49)
    assert schedule == [0, 1, 12, 24, 36, 49]
    assert len(ids) == 16 and all(
        [int(r["epoch"]) for r in rows] == schedule for rows in values.values()
    )
    assert all(len(r["scores"]) == 20 for group in values.values() for r in group)
    measured = pilot_effects(ROOT)
    saved = data("pilot-effects.json")
    assert len(measured) == len(saved) == 12
    for a, b in zip(measured, saved, strict=True):
        for k, v in a.items():
            if isinstance(v, (float, list)):
                assert np.allclose(v, b[k])
            else:
                assert v == b[k]
        assert a["delta"] == pytest.approx(a["mean"] - a["reference"])
    check_svg("pilot.svg", intervals(measured))


def test_duplicate_validation_rejected(tmp_path):
    (tmp_path / "pilot-runs.json").write_text(
        json.dumps(dict(models=[dict(job="m")], fixed_seeds=[1]))
    )
    (tmp_path / "pilot-fixed.csv").write_text(
        "job_id,epoch,env_index,score\nm,0,0,4\nm,0,0,4\n"
    )
    with pytest.raises(ValueError, match="repeated"):
        read_fixed(tmp_path, "pilot")


def test_conditional_labels_and_geometry_diagrams():
    c = data("robustness.json")
    assert c["usage"] == "selected-training-only"
    assert sum(q["success"] for q in c["local"]) == c["cycles"]
    check_svg("robustness.svg", robustness_map(c))
    with pytest.raises(ValueError, match="incomplete"):
        robustness_map(c | dict(local=c["local"][:-1]))
    geom = data("floor.json")
    assert geom["summary"]["scores"]["below"] == 42
    assert geom["summary"]["scores"]["free"]["n"] == 16
    check_svg("floor.svg", floor_diagram(geom))


def test_archive_keeps_terminal_cases_distinct():
    r = data("terminal.json")
    base = r["ranking"]["chosen"]
    assert base["actual_deaths"] == len(r["outcomes"])
    assert base["missed_deaths"] == len(r["missed_deaths"])
    assert r["pairs"]["witnesses"] == sum(
        q.get("replayed", False) for q in r["outcomes"]
    )
    assert r["ranking"]["ranked_survivors"] == sum(
        bool(row["witness"] and row["witness"]["predicted"])
        for row in r["missed_deaths"]
    )
