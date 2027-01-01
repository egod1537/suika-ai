"""Each handoff has exactly one offline training record per study identifier."""

import json
from collections import Counter

import pytest

from planning.candidate_backlog import PAGE, REGISTRY, check, original, render


def test_lee_handoff_roles_provenance_and_model_boundaries():
    data = json.loads(REGISTRY.read_bytes())
    rows = check(data)
    assert render(data) == PAGE.read_text(encoding="utf8")
    assert Counter(q["progress"] for q in rows) == dict(
        related=22, planned=22, reference=7, functional=4, analysis=5
    )
    mapping = {r["id"]: r for r in rows}
    assert {k for k, v in mapping.items() if v["progress"] == "functional"} == {
        "LD13",
        "LD14",
        "LD15",
        "LD18",
    }
    assert "A05D" in mapping["LD15"]["links"]
    assert "VX02" in mapping["LD47"]["links"]
    assert mapping["LD18"]["links"] == ["A02S", "A05S", "A05C", "A05D"]
    for key in ("LD19", "LD21", "LD25", "LD55", "LD60"):
        assert mapping[key]["progress"] == "planned"
    source = [original(r) for r in rows]
    assert check(data, source) == rows
    source[-1]["measure"] = "changed"
    with pytest.raises(ValueError, match="handoff"):
        check(data, source)


@pytest.mark.parametrize(
    "change",
    ["offline", "duplicate", "missing", "unlinked", "job", "unknown", "invented"],
)
def test_backlog_rejects_corruption(change):
    data = json.loads(REGISTRY.read_bytes())
    rows = data["entries"]
    if change == "offline":
        data["scheduler_enabled"] = True
    elif change == "duplicate":
        rows[1] = rows[0]
    elif change == "missing":
        rows.pop()
    elif change == "unlinked":
        rows[0]["links"] = []
    elif change == "job":
        rows[1]["job"] = "none"
    elif change == "unknown":
        rows[2]["links"] = ["not_found"]
    else:
        rows[0]["progress"] = "trained"
    with pytest.raises(ValueError):
        check(data)
