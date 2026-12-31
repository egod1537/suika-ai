import numpy as np
import pytest

from perception.data.schemas import write_json
from planning.noise import MeasuredNoise
from planning.policy import PolicySpec, pack


def sample():
    return dict(
        format="validation-residuals-v2",
        profile="test",
        split="validation",
        calibrated=True,
        windows=1,
        ui={
            k: dict(correct=1, total=1)
            for k in ("can_drop", "gameplay_state", "current_type", "next_type")
        },
        residuals={
            "small-sparse-static": [
                [0.001, -0.005, 0.1, None, 0.93],
                [0.003, -0.003, -0.21, None, 0.96],
            ]
        },
        confidence_map=[0.1] * 9 + [0.99],
        cursor_errors=[0.02],
        extra_objects=[],
        class_confusion={"0": {"1": 1}, "1": {"miss": 1}},
        support={"0": 1, "1": 1, "2": 0},
    )


def inputs():
    data = dict(
        objects=np.zeros((2, 4, 7), np.float32),
        object_mask=np.zeros((2, 4), bool),
        action_mask=np.ones((2, 6), bool),
        danger_timer=np.zeros(2),
    )
    data["global"] = np.zeros((2, 7), np.float32)
    data["global"][:, [0, 2, 5]] = 1
    data["objects"][0, 0] = [0.1, 0.4, 0.2, 0.3, 1, 0, 0]
    data["objects"][0, 1] = [0.2, 0.4, 0.2, 0.3, 0, 1, 0]
    data["object_mask"][0, :2] = True
    return pack(data, observable=True)


def test_validation_only_and_sensor_validity(tmp_path):
    spec = PolicySpec(
        "test", "sha", 6, 3, 2, 4, 7.0, 10.0, 10.0, (0.25, 0.45, 0.65), 0.01, 120
    )
    f = tmp_path / "fixture.json"
    write_json(f, sample())
    noise = MeasuredNoise(f, spec)
    assert noise.unseen == [2]
    obs = inputs()
    copy = {k: v.copy() for k, v in obs.items()}
    noise.reset(44, 0.0)
    result = noise(obs)
    assert all(np.array_equal(result[k], v) for k, v in copy.items())
    noise.reset(44)
    first = noise(obs)
    noise.reset(44)
    again = noise(obs)
    assert all(np.array_equal(again[k], v) for k, v in first.items())
    assert all(np.array_equal(obs[k], v) for k, v in copy.items())
    assert np.array_equal(first["action_mask"], obs["action_mask"])
    assert first["object_mask"].sum() == 1
    assert not first["feature_valid"][0, 1].any() and not first["objects"][0, 1].any()
    assert first["objects"][0, 0, 5] == 1 and not first["objects"][0, 0, 4]
    assert not first["feature_valid"][0, 0, 3] and first["objects"][0, 0, 3] == 0.0
    assert first["confidence"][0, 0] == pytest.approx(0.99)
    d = sample()
    d["extra_objects"] = [[0.2, 0.5, 1, 0.94]]
    d["class_confusion"]["extra"] = {"1": 1}
    write_json(f, d)
    augmented = MeasuredNoise(f, spec)(obs)
    assert augmented["object_mask"].sum() == 3
    assert not augmented["feature_valid"][1, 0, 2:4].any()
    for key, value in (("split", "test"), ("calibrated", False), ("profile", "other")):
        write_json(f, d | {key: value})
        with pytest.raises(ValueError):
            MeasuredNoise(f, spec)
    d["ui"]["can_drop"]["correct"] = 0
    write_json(f, d)
    with pytest.raises(ValueError):
        MeasuredNoise(f, spec)
