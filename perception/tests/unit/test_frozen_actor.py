import json
from types import SimpleNamespace

import pytest

from experiment_runtime.contracts import Limits, Selection
from experiment_runtime.freeze import check_lock, evidence, recipes, verify
from experiment_runtime.profiles import RECIPES, plan
from experiment_runtime.studies import CLASSIC, fingerprint, matrix, resolve
from perception.data.schemas import digest, write_json
from planning.state import seed_for

V = "j" + "1" * 16
T = "j" + "2" * 16
A = "a" + "3" * 24
SHA = "9" * 40


def cohort(root, legacy=False):
    run = root / "runs" / V
    train = root / "runs" / T
    run.mkdir(parents=True)
    train.mkdir(parents=True)
    src = train / "actor.weights.pt"
    src.write_bytes(b"pinned")
    study = resolve(matrix(), "val100-a00", "benchmark")
    if legacy:
        del study["model"]["value_context"]
    checkpoint = dict(id=A, hash=digest(src), job=T, kind="actor", path=src.name)
    q = plan(
        Selection(config_id="nm-val100-a00", idempotency_key="val", checkpoint_id=A),
        "cli",
        SHA,
        V,
    )
    path = run / "manifest.json"
    write_json(
        path,
        dict(
            inputs=dict(checkpoint=checkpoint),
            fingerprint=fingerprint(q),
            environment_sha256=digest(CLASSIC),
            resolved=study,
        ),
    )
    scores = run / "scores.json"
    write_json(
        scores,
        [
            dict(
                split="val",
                episode=i,
                model_version=A,
                illegal=0,
                seed=seed_for("nm-game", "val", study["seeds"]["val"], i),
                termination_reason="gameover",
                drops=1,
                decisions=1,
                actions=[i],
                durations=[50],
                ticks=50,
            )
            for i in range(100)
        ],
    )
    meta = {A: checkpoint}
    for p, k in ((scores, "scores"), (path, "manifest")):
        meta[k] = dict(id=k, job=V, kind=k, hash=digest(p), path=p.name)
    return SimpleNamespace(
        root=root,
        close=lambda: None,
        job=lambda j: dict(state="succeeded"),
        artifacts=lambda j: [v for v in meta.values() if v["job"] == j],
        artifact=meta.__getitem__,
        request=lambda j: (
            q if j == V else SimpleNamespace(job_type="rl_train", seed=41)
        ),
    )


@pytest.mark.parametrize("legacy", (True, False))
def test_freeze_compares_validation_actor_and_registry(tmp_path, monkeypatch, legacy):
    db = cohort(tmp_path, legacy=legacy)
    import experiment_runtime.store

    monkeypatch.setattr(experiment_runtime.store, "Store", lambda **kw: db)
    m = matrix()
    blocks = recipes(db, V)
    assert set(blocks) == {"test_locked", "stress"}
    for name, block in blocks.items():
        m["measurements"]["final"] = block
        resolved = resolve(m, "final", "benchmark")
        check_lock(resolved)
        e = resolved["experiment"]
        assert e["n"] == (100 if name == "test_locked" else 3)
        assert resolved["env"]["max_drops"] == 200000
        if name == "stress":
            assert (
                resolved["env"]["decision_limit_eval"] == 400000
                and resolved["env"]["tick_limit_eval"] == 20000000
            )
        item = RECIPES["nm-val100-a00"] | dict(
            config_id="nm-final",
            seed=resolved["seeds"][name],
            options=dict(study=resolved),
            limits=Limits(
                max_episodes=e["n"], max_wall_seconds=e["seconds"]
            ).model_dump(),
        )
        monkeypatch.setitem(RECIPES, "nm-final", item)
        form = Selection(
            config_id="nm-final", idempotency_key="frozen", checkpoint_id=A
        )
        req = plan(form, "cli", SHA, "j3")
        c = SimpleNamespace(
            req=req,
            options=item["options"],
            input=lambda k: tmp_path / "runs" / T / "actor.weights.pt",
        )
        verify(c)
        other = resolved | dict(model=resolved["model"] | dict(value_context="surface"))
        with pytest.raises(ValueError, match="changed"):
            verify(SimpleNamespace(req=req, options=dict(study=other), input=c.input))
        with pytest.raises(ValueError, match="locked"):
            plan(form.model_copy(update={"checkpoint_id": "another"}), "cli", SHA, "j4")
        with pytest.raises(ValueError, match="locked"):
            plan(
                form.model_copy(update={"limits": Limits(max_wall_seconds=33)}),
                "cli",
                SHA,
                "j5",
            )
        with pytest.raises(ValueError, match="changed"):
            verify(
                SimpleNamespace(
                    req=req.model_copy(update={"checkpoint_id": "other"}),
                    options=c.options,
                    input=c.input,
                )
            )
        for key, val in (("n", 10), ("seconds", 120), ("split", "new"), ("workers", 2)):
            with pytest.raises(ValueError):
                check_lock(resolved | dict(experiment=e | {key: val}))
        with pytest.raises(ValueError):
            check_lock(resolved | dict(seeds=resolved["seeds"] | dict(test_locked=1)))
        with pytest.raises(ValueError):
            check_lock(
                resolved | dict(model=resolved["model"] | dict(feature_set="F3"))
            )
        with pytest.raises(ValueError):
            check_lock(resolved | dict(env=resolved["env"] | dict(tick_limit_eval=17)))
    (tmp_path / "runs" / T / "actor.weights.pt").write_bytes(b"replacement")
    with pytest.raises(ValueError, match="modified"):
        evidence(db, V)


def test_missing_or_incomplete_validation_cannot_freeze(tmp_path):
    db = cohort(tmp_path)
    path = tmp_path / "runs" / V / "scores.json"
    original = json.loads(path.read_text())
    for changed in (
        original[:-1],
        original[:1] * 100,
        [original[0] | dict(illegal=1), *original[1:]],
        [original[0] | dict(termination_reason="evaluation_budget"), *original[1:]],
    ):
        write_json(path, changed)
        db.artifact("scores")["hash"] = digest(path)
        with pytest.raises(ValueError):
            evidence(db, V)
    write_json(path, original)
    with pytest.raises(ValueError, match="modified"):
        evidence(db, V)
