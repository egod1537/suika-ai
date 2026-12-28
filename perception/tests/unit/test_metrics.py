from dataclasses import replace

import pytest

from perception.adapters.type_mapping import remap_observation
from perception.training.metrics import match


def test_gated_one_to_one(profile):
    gt = [dict(x=1.0, y=2.0, type_id=0), dict(x=1.1, y=2.0, type_id=1)]
    pred = [dict(center_xy=[1.05 / profile.width, 0.2], type_id=1)]
    assert match(gt, pred, 0.02, profile) == [(1, 0)]
    assert not match(gt, pred, 0.00001, profile)


def test_external_profile_requires_explicit_semantics(profile):
    other = replace(profile, profile_id="annotated-session/1")
    o = {
        "schema_version": "1",
        "profile_id": other.profile_id,
        "objects": [{"type_id": 2}],
        "global": {"current_type": 2, "next_type": 3},
        "validity": {"policy_ready": True},
    }
    with pytest.raises(ValueError, match="unmapped"):
        remap_observation(o, other, profile, {})
    result = remap_observation(o, other, profile, {2: 0})
    assert (
        result["objects"][0]["type_id"] == 0 and not result["validity"]["policy_ready"]
    )
    assert result["global"]["next_type"] is None and o["objects"][0]["type_id"] == 2
