"""Preserve the full source handoff while tracking review priority independently."""

import json
from collections import Counter

import pytest

from planning.video_backlog import PAGE, REGISTRY, check, fingerprint, original, render


def test_registered_handoff_has_all_timestamps_and_links():
    data = json.loads(REGISTRY.read_bytes())
    rows = check(data)
    assert PAGE.read_text(encoding="utf8") == render(data)
    assert Counter(q["progress"] for q in rows) == {
        "analysis": 2,
        "related": 37,
        "planned": 11,
    }
    source = [original(q) for q in rows]
    assert (
        fingerprint(source)
        == "18d3417a5b5169af9cfbdbbe80b79ded1fef62a76637c132f8e80f7d850424e5"
    )
    assert check(data, source) == rows
    assert len({s["proposal"] for s in source[34:37]}) == 3
    assert rows[41]["priority"] == 1
    source[-1]["title"] = "edited"
    with pytest.raises(ValueError, match="handoff"):
        check(data, source)


@pytest.mark.parametrize(
    "change",
    [
        "submit",
        "duplicate",
        "missing",
        "job",
        "foreign",
        "bad_link",
        "url",
        "ref",
        "mapping",
        "priority",
    ],
)
def test_incomplete_or_executable_record_is_rejected(change):
    data = json.loads(REGISTRY.read_bytes())
    rows = data["entries"]
    if change == "submit":
        data["scheduler_enabled"] = True
    elif change == "duplicate":
        rows[19] = rows[20]
    elif change == "missing":
        rows.pop()
    elif change == "job":
        rows[-1]["job"] = "none"
    elif change == "foreign":
        rows[3]["source"]["related"] = ["LD61"]
    elif change == "bad_link":
        data["links"]["aim"] = "../other"
    elif change == "url":
        rows[16]["source"]["references"][0]["url"] = "file:///video"
    elif change == "ref":
        rows[-1]["source"]["references"].pop()
    elif change == "mapping":
        rows[1]["links"] = ["vx1"]
    else:
        rows[15]["priority"] = True
    with pytest.raises(ValueError):
        check(data)
