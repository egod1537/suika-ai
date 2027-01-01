import json
import math
import os
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from perception.data.motion import motion_labels, replay_frames
from perception.inference.motion import (
    History,
    MotionHead,
    derivative,
    infer,
    masked_loss,
)
from perception.training.motion import error, score_errors

SETTINGS = json.loads(
    (Path(__file__).resolve().parents[2] / "configs/experiments/next.json").read_bytes()
)["motion"]


def test_derivatives_and_wrap():
    obj = dict(
        x=2.0,
        y=3.0,
        angle_visible=True,
        merged=False,
        vx=1.0,
        vy=2.0,
        omega=4.0,
        type_id=1,
        entity_id=2,
        regression_valid=True,
    )
    newer = obj | dict(vx=1.4, vy=1.8, omega=4.08)

    def derive(old, new, dt=0.04):
        return motion_labels(old, new, dt, max_speed=25, max_gap=0.05)

    a = derive(obj, newer)
    assert [a["ax"], a["ay"], a["alpha"]] == pytest.approx([10, -5, 2])
    for changed in [
        dict(entity_id=3),
        dict(type_id=3),
        dict(merged=True),
        dict(x=-1.0),
        dict(regression_valid=False),
    ]:
        v = derive(obj, newer | changed)
        assert v["ax"] is None and v["alpha"] is None
    assert (
        not derive(None, obj)["linear_valid"]
        and not derive(obj, newer, 0.0)["linear_valid"]
    )
    assert not derive(obj, newer, 0.2)["angular_valid"]
    assert derive(obj | dict(angle_visible=False), newer)["alpha"] is None
    assert error("theta", -math.pi + 0.1, math.pi - 0.1) == pytest.approx(0.2)
    out = derivative([(0, [0.0, 2.0]), (0.1, [0.01, 2.2]), (0.3, [0.09, 2.6])])
    assert out["difference"] == pytest.approx([0.4, 2.0])
    assert out["acceleration"] == pytest.approx([2.0, 0.0])
    with pytest.raises(ValueError):
        derivative([(1, [1, 2]), (1, [5, 6])])
    assert score_errors([(1, 2), (0, 0)], 4)["coverage"] == 0.5


@pytest.mark.parametrize("length,acc", [(4, False), (4, True), (8, True)])
def test_tracks_inference_and_masked_gradients(length, acc):
    s = SETTINGS | dict(history=length, acceleration=acc)
    p = SimpleNamespace(
        width=6.0, height=9.0, hz=50, type_ids=[0, 1], velocity_reference=4.0
    )
    h = History(s, p)
    b = np.zeros((90, 60, 3), np.uint8)
    b[45:] = 230
    obj = dict(
        track_id=1,
        center_xy=[0.5, 0.5],
        radius_normalized=0.08,
        confidence=0.95,
        type_id=0,
        cnn_velocity_xy=[0.1, 0.0],
    )
    for i in range(length):
        out = h.update(b, [obj], i * 0.04, pixels=True)
    observation = out[0]
    assert len(observation.features) == length and observation.orientation
    assert ("fit8" in observation.estimates) == (length == 8)
    net = MotionHead(s).eval()
    infer(net, s, out, "cpu")
    assert ("ax" in observation.estimates["direct"]) == acc
    x = torch.from_numpy(observation.chips[None])
    z = torch.from_numpy(observation.features[None])
    a = torch.full((1, 1), torch.nan)
    y = torch.full((1, 6), torch.nan)
    valid = torch.zeros((1, 7), dtype=torch.bool)
    loss, _ = masked_loss(net(x, z), a, y, valid, s)
    assert float(loss.detach()) == 0
    loss.backward()
    assert all(torch.count_nonzero(w.grad) == 0 for w in net.parameters())
    valid[0, 0] = True
    y[0, 0] = 3.0
    loss, _ = masked_loss(net(x, z), a, y, valid, s)
    loss.backward()
    assert torch.isfinite(loss) and loss.detach() > 0
    assert all(torch.isfinite(w.grad).all() for w in net.parameters())
    for index, event in enumerate(
        (dict(type_id=1), dict(track_id=3), dict(center_xy=[0.1, 0.8]), {})
    ):
        new = h.update(
            np.zeros_like(b), [obj | event], (length + index) * 0.04, pixels=True
        )[0]
        assert len(new.features) == 1 and not new.orientation
    with pytest.raises(ValueError):
        h.update(b, [obj, obj], 1.0, pixels=False)
    assert not h.update(b, [], 1.2, pixels=True)
    assert len(h.update(b, [obj], 1.24, pixels=True)[0].features) == 1


def test_captured_motion_labels_require_exact_replay(tmp_path):
    sim = pytest.importorskip("merge_sim")
    from perception.data.provider_web import (
        CLASSIC,
        trajectory,
        visible_body,
        web_profile,
    )

    p = web_profile()
    seed = 0
    ep = dict(
        seed=seed,
        policy="random",
        config_hash=p.config_hash,
        episode_id="test",
        labels="labels.json",
        ticks=[2, 4, 6, 8],
    )
    plan = trajectory(seed, p, "random", 42)
    env = sim.Simulator(CLASSIC, debug_events=True)
    env.reset(seed)
    a = plan.actions[0]
    env.begin_desktop_decision_at_position(a, env.action_position(a))
    labels = []
    for t in range(1, 9):
        env.tick()
        if t in ep["ticks"]:
            frame = env.frame_state()
            labels.append(
                dict(
                    tick=t,
                    label_tick=t,
                    timestamp=t / p.hz,
                    frame_index=len(labels),
                    provenance={},
                    objects=[
                        asdict(visible_body(o, frame, p)) for o in frame["objects"]
                    ],
                )
            )
    ds = SimpleNamespace(profile=p, checked=lambda filename: tmp_path / filename)
    ds.checked("labels.json").write_text(json.dumps(labels))
    out = replay_frames(ds, ep, SETTINGS)
    assert out[0]["objects"] and not out[0]["objects"][0]["linear_valid"]
    assert out[-1]["objects"][0]["linear_valid"]
    labels[0]["objects"][0]["y"] += 1.0
    ds.checked("labels.json").write_text(json.dumps(labels))
    with pytest.raises(ValueError, match="pose mismatch"):
        replay_frames(ds, ep, SETTINGS)


@pytest.mark.parametrize("length,acc", [(4, False), (4, True), (8, True)])
def test_training_backward_on_reserved_device(length, acc):
    device = os.environ.get("SUIKA_STUDY_DEVICE", "cpu")
    s = SETTINGS | dict(history=length, acceleration=acc)
    net = MotionHead(s).to(device)
    opt = torch.optim.AdamW(net.parameters())
    for n in (s["batch"], 5):
        x = torch.randint(0, 255, (n, length, 24, 24, 3), dtype=torch.uint8).to(device)
        g = torch.randn(n, length, 9).to(device)
        mask = (torch.rand(n, 7) > 0.3).to(device)
        out = net(x, g)
        loss, terms = masked_loss(
            out, torch.randn(n, 1).to(device), torch.randn(n, 6).to(device), mask, s
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(
            net.parameters(), 2.0, error_if_nonfinite=True
        )
        opt.step()
        assert torch.isfinite(terms).all().item() and grad.item() > 0


def test_frozen_web_measurement(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from experiment_runtime import holdout as h
    from experiment_runtime.profiles import RECIPES, input_kinds
    from experiment_runtime.studies import matrix, resolve
    from perception.data.validate import tasks

    m = matrix()
    c = resolve(m, "web-holdout", "benchmark")["experiment"]
    e = resolve(m, "p-test", "benchmark")["experiment"]
    assert all(c[k] == e[k] for k in ("split", "n", "per", "collection_seed"))
    assert e["split"] == "test_locked" and not e["motion"]["train"]
    assert input_kinds(RECIPES["nm-p-test"]) == dict(
        dataset="vision-holdout", checkpoint="motion-model"
    )
    assert not any(
        input_kinds(item).get("dataset") == "vision-holdout"
        and item["job_type"] != "perception_eval"
        for item in RECIPES.values()
    )
    rows = tasks(1000, 25, c["collection_seed"], test_only=True)
    assert len(rows) == 40 and all(r["split"] == "test" for r in rows)

    def make(name, data):
        p = tmp_path / name
        p.write_text("\n".join(json.dumps(r) for r in data))
        return SimpleNamespace(
            manifest=dict(
                layout="a",
                board_size=[256, 384],
                test_only=True,
                seed=c["collection_seed"],
                splits=dict(train=0, val=0, test=1000),
            ),
            profile="web",
            checked=lambda _: p,
            hash=name,
            episodes=data,
        )

    monkeypatch.setattr(h, "is_web", lambda p: p == "web")
    src = make("source", tasks(1000, 50, 379753))
    ds = make("test", rows)
    h.check_partition(ds, src, e)
    with pytest.raises(ValueError, match="overlapping"):
        h.check_partition(ds, make("source2", rows[:1]), e)
    ds.manifest["test_only"] = False
    with pytest.raises(ValueError, match="unexpected"):
        h.check_partition(ds, src, e)
    m["measurements"]["p-test"]["changes"]["motion.train"] = True
    with pytest.raises(ValueError, match="invalid motion"):
        resolve(m, "p-test", "benchmark")


def test_common_body_comparison_does_not_favor_missing_tracks():
    from experiment_runtime.compare_motion import measurements

    def frame(i, value=None, gt=-3.14, tick=32):
        return json.dumps(
            dict(
                episode="e" + str(i),
                frame=3,
                tick=tick,
                samples=[
                    dict(
                        id=1,
                        type=2,
                        gt=dict(theta=gt),
                        estimates={}
                        if value is None
                        else dict(direct=dict(theta=value)),
                    )
                ],
            )
        )

    def compare(a, b):
        return measurements(
            [a, b], ["p03", "p04"], ["direct", "direct"], seed=5, draws=100
        )

    first = [frame(i, 3.14) for i in range(3)]
    second = [frame(0, -3.04), frame(1), frame(2, -2.94)]
    r = compare(first, second)["rows"]
    assert all(
        (a["common"], a["valid"], a["episodes"]) == (2, 3, 2) and a["limited"]
        for a in r
    )
    assert (
        r[0]["mae"] < 0.004
        and r[1]["mae"] == pytest.approx(0.15)
        and r[2]["mae"] == pytest.approx(3.14)
    )
    assert r[1]["ci95"][0] > 0
    for bad in (frame(0, 2, 1), frame(0, 3, tick=34)):
        with pytest.raises(ValueError):
            compare(first, [bad, *second[1:]])
    with pytest.raises(ValueError):
        compare(first, second[:1])


def test_detector_ledger_rejects_swapped_frozen_weights():
    from experiment_runtime.holdout import frozen
    from experiment_runtime.studies import matrix, resolve

    m = matrix()
    exp = resolve(m, "p-mixed-locked", "benchmark")["experiment"]
    req = SimpleNamespace(checkpoint_id=exp["comparison"]["ordinary"]["checkpoint"])
    c = SimpleNamespace(req=req)
    with pytest.raises(ValueError, match="wrong frozen detector"):
        frozen(c, exp)
    req.checkpoint_id = exp["comparison"]["mixed"]["checkpoint"]
    exp["frozen"]["source"] = exp["comparison"]["ordinary"]["source"]
    with pytest.raises(ValueError, match="wrong frozen detector"):
        frozen(c, exp)
