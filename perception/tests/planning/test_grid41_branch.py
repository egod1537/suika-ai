"""The paired 41-bin film is fixed to the first audited training episode."""

import platform
from copy import deepcopy

import pytest

from experiment_runtime.contracts import digest_obj
from planning.grid41.branch_film import CASE, footage, origin, read, validate


def test_case_tracks_the_audit_and_rejects_changes():
    doc = read(CASE)
    original = validate(doc, origin())
    assert len(original["prefix"]) == 199 and [31, 18] in original["beam_replies"]
    for key, value in (
        ("paths", []),
        ("hold", 27),
        ("beam_replies", [[30, 20]]),
        ("prefix", [41] * 199),
    ):
        wrong = deepcopy(original)
        wrong[key] = value
        with pytest.raises(ValueError, match="200th"):
            validate({"record": wrong, "sha256": digest_obj(wrong)}, origin())
    with pytest.raises(ValueError, match="200th"):
        validate(doc, origin() + 1)


@pytest.mark.skipif(
    (platform.system(), platform.machine()) != ("Darwin", "arm64"),
    reason="recording build",
)
def test_tick_alignment_of_first_release_and_next():
    r = validate(read(CASE), origin())
    info, left = footage(r, 0)
    right_info, right = footage(r, 1)
    assert info == right_info and left[0]["balls"] == right[0]["balls"]
    assert len(left) == 10 and len(right) == 84
    assert left[-1]["ended"] and not right[-1]["ended"]
    assert [
        (i, f["score"])
        for i, f in enumerate(right)
        if i == 0 or f["score"] != right[i - 1]["score"]
    ] == [
        (0, 1886),
        (2, 1914),
        (3, 1950),
        (6, 1951),
        (59, 1957),
        (60, 1967),
        (61, 1982),
    ]
    assert [f["action"] for f in right] == [31] * 35 + [18] * 49
