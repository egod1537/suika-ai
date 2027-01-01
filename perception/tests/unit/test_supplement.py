import json
import os
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from experiment_runtime.profiles import RECIPES, input_kinds
from experiment_runtime.studies import matrix, resolve
from perception.contracts import Label
from perception.data.transforms import Geometry, inputs
from perception.models.loss import targets
from perception.models.model import PerceptionModel
from perception.training.supplement import (
    assess,
    block_order,
    optimizer_for,
    rank,
    train_epoch,
)


def settings():
    return resolve(matrix(), "late-smoke", "benchmark")["experiment"]


def test_sampling_and_profile_guards():
    o = block_order([12, 31, 45], 104, 8, 6)
    assert o == block_order([12, 31, 45], 104, 8, 6) and o != block_order(
        [12, 31, 45], 104, 7, 6
    )
    assert len(o) == 104 and sorted(o[:45]) == sorted(o[45:90]) == list(range(45))
    assert input_kinds(RECIPES["nm-late-smoke"]) == dict(
        dataset="vision-rare", checkpoint="vision-model"
    )
    for bad in ([], [0], [1, 1], [3, 2]):
        with pytest.raises(ValueError):
            block_order(bad, 5, 3, 2)
    for k, v in (
        ("batch", 3),
        ("split", "test_locked"),
        ("min_recall", 0),
        ("max_f1_loss", 0.04),
        ("min_games", 1),
    ):
        m = matrix()
        m["measurements"]["late-smoke"][k] = v
        with pytest.raises(ValueError):
            resolve(m, "late-smoke", "benchmark")


def test_requires_two_supported_tiers_and_preserves_routine_vision():
    cfg = settings()
    gate = matrix()["selection"]
    good = dict(f1=0.99, center_px=0.5, small=0.995, overflow=0)
    tier = dict(n=16, recall=0.88, precision=0.94, f1=0.9)
    late = good | dict(
        classes={"9": tier, "10": tier},
        episodes={k: dict(classes={"9": tier, "10": tier}) for k in ("a", "b", "c")},
    )
    main = dict(ordinary=good, late=late)
    assert rank(main, main, gate, cfg) == (0.9, 0.99, 0.99, -0.5)
    for change in (
        dict(f1=0.979),
        dict(small=0.97),
        dict(center_px=None),
        dict(overflow=1),
    ):
        assert rank(main | dict(ordinary=good | change), main, gate, cfg) is None
    for k in ("9", "10"):
        for fault in (dict(n=0), dict(recall=0.5), dict(precision=None)):
            new = late | dict(classes=late["classes"] | {k: tier | fault})
            assert rank(main | dict(late=new), main, gate, cfg) is None


def test_mixed_updates_preserve_ui_and_match_shapes(profile, baseline):
    p = replace(profile, types=11, type_ids=tuple(range(11)))
    geo = Geometry(p, (128, 192))
    frame = np.full((200, 144, 3), 120, np.uint8)
    device = os.environ.get("SUIKA_STUDY_DEVICE", "cpu")

    class Dataset:
        profile = p
        geometry = geo
        ends = [2]

        def __init__(self, k):
            self.label = Label(1, k, 3, 3, 1.5, 1, 2)

        def __len__(self):
            return 2

        def raw(self, j):
            return [
                (
                    frame,
                    dict(
                        episode_id="demo",
                        frame_index=i,
                        timestamp=0.04 * i,
                        objects=[asdict(self.label)],
                        ui={},
                    ),
                )
                for i in range(4)
            ]

        def __getitem__(self, j):
            return inputs([frame] * 4, [0.04 * i for i in range(4)], geo), targets(
                [self.label], {}, geo
            )

    data = [Dataset(9), Dataset(10)]
    net = PerceptionModel(p).to(device)
    ui_before = {k: v.detach().clone() for k, v in net.ui.state_dict().items()}
    logits = net.dense.heads["class_center_logits"].weight
    before = logits.detach().clone()
    cfg = settings() | dict(steps=2)
    progress = lambda *_: None
    metrics = train_epoch(
        net, optimizer_for(net, cfg), data, device, cfg, baseline, 4, progress
    )
    assert metrics["loss"] > 0 and metrics["tier9"] == metrics["tier10"] == 4
    assert not torch.equal(before, logits) and all(
        torch.equal(net.ui.state_dict()[k], v) for k, v in ui_before.items()
    )
    scores = assess(net, data, device, 0.9, 4, progress)
    assert (
        scores["ordinary"]["windows"] == 2 and scores["late"]["classes"]["10"]["n"] == 2
    )
    assert len(scores["calibration"]) == 10
    json.dumps(scores, allow_nan=False)


def test_resume_mixed_fit_reuses_epoch_boundary_only(
    tmp_path, monkeypatch, profile, baseline
):
    from types import SimpleNamespace

    from experiment_runtime import supplement as job
    from perception.data.schemas import digest
    from perception.training import checkpoint as cp

    p = replace(profile, types=11, type_ids=tuple(range(11)))
    study = resolve(matrix(), "late-smoke", "benchmark")
    spec = study["experiment"]
    spec.update(epochs=2, steps=2, batch=4)
    parent = tmp_path / "base.weights.pt"
    cp.save(
        parent,
        dict(
            identity=dict(
                profile=asdict(p),
                schema=p.schema,
                dataset_hash=spec["base"],
                split_hashes={},
            ),
            model=PerceptionModel(p).state_dict(),
            baseline=baseline | dict(size=[128, 192]),
            inference=dict(calibrated=True, panel="web", threshold=0.35),
            source="web",
        ),
    )
    spec["detector"] = digest(parent)
    req = SimpleNamespace(seed=41, config_hash="mock", git_commit="original")
    files = {}
    prev = {}
    c = SimpleNamespace(
        path=tmp_path,
        req=req,
        options=dict(study=study, device="cpu"),
        input=lambda key: parent,
        resume={},
        output=lambda k, v: files.update({k: v}),
        checkpoint=lambda stage, data: prev.update(stage=stage, data=data),
        progress=lambda *a, **kw: None,
        stopping=lambda: False,
    )
    row = dict(
        f1=0.99,
        small=0.98,
        center_px=0.5,
        classes={k: dict(f1=0.8) for k in ("9", "10")},
    )
    result = dict(ordinary=row, late=row, calibration=[dict(n=1, accuracy=1.0)] * 10)
    monkeypatch.setattr(job, "datasets", lambda *a: ([[0], [0]], [[0], [0]]))
    monkeypatch.setattr(job, "assess", lambda *a: result)
    monkeypatch.setattr(job, "configure", lambda device: None)
    monkeypatch.setattr(
        cp, "identity", lambda *a: dict(schema=p.schema, profile=asdict(p))
    )
    monkeypatch.setattr(job, "rank", lambda *a: (0.99,))
    done = []

    def fit(*a):
        if len(done) == 1 and not c.resume:
            raise InterruptedError
        done.append(a[-2])
        return dict(loss=1.0)

    monkeypatch.setattr(job, "train_epoch", fit)
    with pytest.raises(InterruptedError):
        job.run(c)
    assert prev["data"]["epoch"] == 1 and not files
    c.resume = prev.copy()
    c.resume["data"] = prev["data"] | dict(sha="x")
    with pytest.raises(ValueError, match="pin mismatch"):
        job.run(c)
    c.resume = prev.copy()
    result = job.run(c)
    assert result["step"] == 4 and result["selected_epoch"] == 1 and len(set(done)) == 2
    assert files["vision-model"] == "selected.weights.pt"
    assert len((tmp_path / "epochs.jsonl").read_text().splitlines()) == 2
