from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiment_runtime.profiles import RECIPES, input_kinds
from experiment_runtime.screen import check, delta, policy_response, reference, summary
from experiment_runtime.studies import matrix, resolve
from perception.contracts import Profile
from perception.data.provider_web import decision_clips
from perception.data.validate import tasks
from planning.policy import V2, Actor, StudySpec


def test_capture_schedules_only_whole_ready_windows():
    plan = SimpleNamespace(boundaries=[50, 90, 150, 190, 201], terminal=True)
    bursts = decision_clips(plan, 3, 2)
    assert bursts == [[44, 46, 48, 50], [144, 146, 148, 150], [184, 186, 188, 190]]
    with pytest.raises(ValueError):
        decision_clips(plan, 5, 2)
    with pytest.raises(ValueError):
        decision_clips(SimpleNamespace(boundaries=[90, 95], terminal=False), 2, 2)
    with pytest.raises(ValueError):
        tasks(5, 5, 116, decision_only=True, test_only=True)
    e = resolve(matrix(), "screen-sensor", "benchmark")["experiment"]
    count = e["n"] * e["per"]
    episodes = [
        r | dict(starts=list(range(0, e["per"] * 4, 4)))
        for r in tasks(count, e["per"], e["collection_seed"], decision_only=True)
    ]
    assert {r["split"] for r in episodes} == {"val"}
    ds = SimpleNamespace(
        manifest=dict(
            seed=e["collection_seed"],
            decision_only=True,
            windows=count,
            frames=4 * count,
        ),
        episodes=episodes,
    )
    check(ds, e)
    with pytest.raises(ValueError, match="overlapping"):
        check(ds, e | dict(previous_seed=e["collection_seed"]))
    assert input_kinds(RECIPES["nm-screen-policy"]) == {
        "dataset": "screen-states",
        "checkpoint": "actor",
    }
    for item in RECIPES.values():
        if input_kinds(item).get("dataset") in ("screen-states", "vision-decisions"):
            assert item["job_type"] in ("perception_eval", "rl_eval")


def test_reference_pack_and_public_actor():
    p = Profile(
        profile_id="camera",
        config_hash="test",
        width=6.208,
        height=8.979,
        types=2,
        spawnable=2,
        radii=(0.23, 0.30),
        type_ids=(0, 1),
        max_objects=5,
        policy_version="merge-4",
        action_bins=512,
        velocity_reference=10.0,
        hz=50,
    )
    spec = StudySpec(
        p.profile_id,
        "fixture",
        517,
        2,
        2,
        5,
        6.208,
        8.979,
        10.0,
        p.radii,
        0.01,
        50,
        version=V2,
        x_bounds=(0.444, 5.604),
        head="surface",
        wait_ticks=(3, 5, 13, 25, 50),
    )
    obs = dict(
        objects=[
            dict(
                entity_id=456,
                visible_fraction=1.0,
                regression_valid=True,
                x=3.104,
                y=0.8979,
                vx=1,
                vy=2,
                type_id=1,
            )
        ],
        ui=dict(
            current_type=0,
            next_type=1,
            drop_x=0.5,
            gameplay_state="playing",
            can_drop=True,
            score=2500,
        ),
    )
    ref = reference(obs, p)
    np.testing.assert_allclose(ref["objects"][0, 0], [0.5, 0.1, 0.1, 0.2, 0, 1])
    obs["ui"]["score"] = 0
    obs["objects"][0]["entity_id"] = 999
    for k, v in reference(obs, p).items():
        np.testing.assert_array_equal(v, ref[k])
    actor = Actor(spec).eval()
    with torch.inference_mode():
        action, probs = policy_response(actor, ref)
    assert action in range(517) and probs.sum() == pytest.approx(1.0)
    with pytest.raises(ValueError, match="nonpublic"):
        policy_response(actor, ref | dict(seed=0))
    obs["ui"]["next_type"] = None
    assert reference(obs, p) is None


def test_conditional_statistics_report_wait_switches_and_missing_windows():
    prob = np.ones(517) / 517.0
    a, b, w = (0, prob), (511, prob), (513, prob)
    records = [
        dict(episode=i, **delta(a, v, 0.444, 5.604, 0.15))
        for i, v in enumerate([a, b, w])
    ]
    r = summary(records, 4, 13, 100)
    assert r["coverage"] == 0.75 and r["both_drop"] == 2
    assert r["identical"] == r["wait_flip"] == pytest.approx(1 / 3)
    assert r["within"] == 0.5 and r["delta_x"] == pytest.approx(2.58)
    assert r["episode_ci"]["wait_flip"]["n"] == 3
    assert r["episode_ci"]["delta_x"]["n"] == 2


def test_saved_partial_guide_requires_two_dark_sides_and_several_rows():
    from perception.inference.web_panel import check_panel, crop_line

    board = np.full((371, 256, 3), 125, np.uint8)
    assert not crop_line(board)
    board[100:108, 127:129] = 255
    assert crop_line(board)
    state_ui = np.full((4, 64, 192, 3), 145, np.uint8)
    values, conf = dict(current_type=3), {}
    check_panel(state_ui, values, conf, board)
    assert values["can_drop"] is False
    values.update(current_type=3)
    check_panel(state_ui, values, conf, board, saved_cue=True)
    assert values["can_drop"] and values["current_type"] == 3
    assert not crop_line(np.roll(board, 2, axis=1)) and not crop_line(board[:-1])
    board[100:108, 131] = 254
    assert not crop_line(board)
    board[:] = 80
    board[100:156:2, 127:129] = 255
    assert not crop_line(board)
    assert not crop_line(np.full_like(board, 255))
    check_panel(
        state_ui, values, conf, np.zeros((1080, 1920, 3), np.uint8), saved_cue=True
    )
    assert not values["can_drop"] and values["current_type"] is None


def test_inference_archive_keeps_alternate_spatial_heads_without_trainer(tmp_path):
    import zipfile

    from planning.isolated import archive
    from planning.rgb_worker import FORBIDDEN

    path = tmp_path / "infer.pyz"
    assert len(archive(path)) == 64
    with zipfile.ZipFile(path) as bundle:
        names = set(bundle.namelist())
        assert {"planning/contours.py", "planning/policy.py", "__main__.py"} <= names
        for name in FORBIDDEN:
            prefix = name.replace(".", "/")
            assert not any(
                k == prefix + ".py" or k.startswith(prefix + "/") for k in names
            )


def test_causal_motion_order_masks_and_coverage():
    from experiment_runtime.screen_motion import (
        coverage,
        estimated_motion,
        reference_motion,
    )

    tracks = [dict(track_id=6), dict(track_id=2)]
    a, b = [
        SimpleNamespace(estimates=dict(direct=v))
        for v in [
            dict(omega=0.0, theta=0.0, vx=1.0),
            dict(ax=3.0, ay=0.0, theta=np.pi / 2),
        ]
    ]
    measured, valid = estimated_motion(tracks, [a, b], 4)
    assert measured.shape == (4, 6)
    np.testing.assert_allclose(
        measured[:2], [[1, 0, 0, 3, 0, 0], [0, 1, 0, 0, 0, 0]], atol=1e-6
    )
    assert valid[:2].tolist() == [
        [True, True, False, True, True, False],
        [True, True, True, False, False, False],
    ]
    assert not valid[2:].any()
    with pytest.raises(ValueError, match="duplicate"):
        estimated_motion([tracks[0]] * 2, [a, b], 4)
    with pytest.raises(ValueError, match="overflow"):
        estimated_motion(tracks, [a, b], 1)

    def body(**kw):
        return (
            dict(
                visible_fraction=1,
                regression_valid=True,
                angle_visible=True,
                angle=0,
                angular_valid=False,
                linear_valid=False,
                omega=4,
                alpha=5,
            )
            | kw
        )

    frame = dict(
        objects=[
            body(visible_fraction=0),
            body(),
            body(regression_valid=False),
            body(angular_valid=True, linear_valid=True, ax=0, ay=0),
        ]
    )
    data, ok = reference_motion(frame, 4)
    assert ok[0].tolist() == [True, True, False, False, False, False]
    assert ok[1].all() and not ok[2:].any() and data[1, 5] == 5
    both = dict(
        reference_motion_valid=[ok],
        estimate_motion_valid=[valid],
        reference_object_mask=[[True, True, False, False]],
        estimate_object_mask=[[True, True, False, False]],
    )
    assert coverage(both)["estimate"]["valid"]["omega"] == 1
    with pytest.raises(ValueError, match="padding"):
        coverage(both | dict(estimate_object_mask=[[False] * 4]))


def test_motion_image_and_head_pins_are_explicit():
    m = matrix()
    read = resolve(m, "screen-motion", "benchmark")["experiment"]
    response = resolve(m, "screen-fields", "benchmark")["experiment"]
    assert read["dynamics"]["hash"] == response["motion_sha"]
    assert read["dynamics"]["observations"] == response["observations"]
    assert read["split"] == response["split"] == "val"
    m["measurements"]["screen-motion"]["dynamics"]["head"] = "not-a-registered-id"
    with pytest.raises(ValueError, match="pins"):
        resolve(m, "screen-motion", "benchmark")
