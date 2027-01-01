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
    assert not any(noise.counts.values())
    assert all(np.array_equal(result[k], v) for k, v in copy.items())
    noise.reset(44)
    first = noise(obs)
    noise.reset(44)
    again = noise(obs)
    assert noise.counts == dict(
        perturbed_inputs=2,
        perturbed_objects=2,
        missed_objects=1,
        relabeled_objects=1,
        inserted_objects=0,
    )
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
    with_extras = MeasuredNoise(f, spec)
    augmented = with_extras(obs)
    assert with_extras.counts["inserted_objects"] == 2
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


def test_rollout_counts_only_played_observations(tmp_path):
    from planning.policy import ActorCritic
    from planning.rollout import Worlds, collect, spec_for

    spec = spec_for("surface")
    d = sample()
    d.update(
        profile=spec.profile_id,
        support={str(i): 1 for i in range(spec.types)},
        class_confusion={str(i): {str(i): 1} for i in range(spec.types)},
    )
    path = tmp_path / "fixture.json"
    write_json(path, d)
    perturb = MeasuredNoise(path, spec)
    cfg = dict(
        gamma=0.995,
        gae_lambda=0.95,
        reward_scale=48.0,
        observable=True,
        noise_profile="test",
    )
    worlds = Worlds(2, 1, 744, spec=spec)
    result = collect(worlds, ActorCritic(spec), 4, 0, cfg, perturb=perturb)
    assert perturb.counts["perturbed_inputs"] == 10
    assert result.metrics["perturbed_inputs"] == 8
    assert result.metrics["perturbed_objects"] > 0
    assert result.metrics["inserted_objects"] == 0
    assert (
        not result.metrics["relabeled_objects"] and not result.metrics["missed_objects"]
    )
    assert "perturbed_inputs" not in result.inputs


@pytest.mark.parametrize("rounds", [2, 5, 98, 489])
def test_noise_checkpoint_selection_requires_real_exposure(rounds):
    from planning.ppo import noise_fraction, trained_with_noise

    fractions = [noise_fraction(i, rounds) for i in range(rounds)]
    assert fractions == sorted(fractions)
    assert fractions[0] == 0 and fractions[-1] == 0.8
    for i, p in enumerate(fractions):
        assert not trained_with_noise(p, {"total_perturbed_objects": 0})
        assert trained_with_noise(p, {"total_perturbed_objects": 204}) == (
            2 * i >= rounds
        )


def test_finetune_requires_matched_ppo_and_clean_validation():
    from experiment_runtime.profiles import RECIPES, input_kinds
    from planning.ppo import same_ppo_source

    for suffix in ("", "-s02"):
        a, b = (RECIPES[f"nm-{name}{suffix}-pilot"] for name in ("clean", "noise"))
        assert input_kinds(a) == {"checkpoint": "search-model"}
        assert input_kinds(b) == {
            "checkpoint": "search-model",
            "dataset": "noise-profile",
        }
        clean, noisy = (r["options"]["study"] for r in (a, b))
        assert clean["ppo"] == noisy["ppo"]
        assert clean["reward"] == noisy["reward"]
        assert clean["env"] == noisy["env"]
        assert clean["model"] == dict(noisy["model"], observation="oracle")
        for arm in (clean, noisy):
            assert arm["experiment"]["initialization"] == "ppo"
            assert arm["experiment"]["validation_observation"] == "oracle"
    raw = dict(
        identity=dict(seed=73, algorithm="ppo"), normalization=dict(reward_scale=48.0)
    )
    assert same_ppo_source(raw, 73, 48.0)
    assert not same_ppo_source(raw, 41, 48.0)
    assert not same_ppo_source(raw, 73, 32.0)
    raw["identity"]["algorithm"] = "imitation"
    assert not same_ppo_source(raw, 73, 48.0)


def test_camera_finetune_reuses_native_action_spec():
    pytest.importorskip("merge_sim")
    from experiment_runtime.studies import matrix, resolve
    from planning.study_policy import policy_for

    m = matrix()
    for name, suffix in (("a00", ""), ("s02", "-s02")):
        source = policy_for(resolve(m, name, "confirm"))
        for prefix in ("noise", "clean"):
            assert policy_for(resolve(m, prefix + suffix, "smoke")) == source
