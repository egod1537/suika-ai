"""Bounded operator-only projections. Synthetic files never enter the experiment ledger."""

import gzip
import hashlib
import json
import sqlite3

import pytest

from experiment_runtime.contracts import Selection
from experiment_runtime.profiles import RECIPES, plan
from perception.data.schemas import write_json
from planning.spatial.diagnostics import from_rows, overlay
from planning.spatial.stages import StageLedger, summarize
from research_dashboard import strategy

JOB = "j" + "a" * 16
PARENT = "j" + "b" * 16


class Fixture:
    def __init__(self, root):
        self.root = root
        self.db = sqlite3.connect(":memory:")
        self.db.row_factory = sqlite3.Row
        self.db.execute(
            "create table artifacts(job text,kind text,path text,hash text,bytes int)"
        )
        self.db.execute("create table jobs(id text,seq int)")
        self.db.execute("create table requests(id text,body text)")
        self.reqs = {}

    def add(self, j, key, checkpoint=None):
        req = plan(
            Selection(
                config_id=key, idempotency_key="fixture", checkpoint_id=checkpoint
            ),
            "cli",
            "c" * 40,
            j,
        )
        self.reqs[j] = req
        path = self.root / "runs" / j
        path.mkdir(parents=True)
        self.db.execute("insert into jobs values(?,?)", (j, len(self.reqs)))
        self.db.execute(
            "insert into requests values(?,?)", (j, json.dumps(req.model_dump()))
        )
        self.record(
            j,
            "manifest",
            dict(
                request=req.model_dump(),
                git=req.git_commit,
                config_hash=req.config_hash,
                resolved=RECIPES[key]["options"]["study"],
            ),
        )
        return path, req

    def record(self, j, kind, value, *, lines=False):
        target = self.root / "runs" / j / (kind + ".json")
        if lines:
            target.write_text("".join(json.dumps(q) + "\n" for q in value))
        else:
            write_json(target, value)
        data = target.read_bytes()
        self.db.execute(
            "insert into artifacts values (?,?,?,?,?)",
            (j, kind, target.name, hashlib.sha256(data).hexdigest(), len(data)),
        )
        return target

    def artifact(self, k):
        return {"job": PARENT}

    def request(self, j):
        return self.reqs[j]

    def job(self, j):
        return dict(state="succeeded", stage="succeeded", reason_code=None)


def compressed(path, record):
    path.write_bytes(gzip.compress(json.dumps(record).encode()))


def example_stage(seed):
    ledger = StageLedger()
    for i in range(65):
        ledger.step(4, [], live=i < 64)
    stats = summarize([ledger.finish(seed=seed, score=0, ended=True)])
    stats["stages"]["W"]["hidden"] = "must_not_leak"
    stats["windows"][0]["other"] = "must_not_leak"
    return stats


def fixture_runs(tmp_path):
    db = Fixture(tmp_path)
    _, req = db.add(PARENT, "nm-spatial-b1-pilot")
    val = dict(
        mean_score=100,
        median_score=96,
        mean_drops=15,
        double_removals=0,
        decision_p95_ms=0.2,
    )
    db.record(
        PARENT,
        "result",
        dict(job_id=PARENT, result=dict(final_validation=val), elapsed=2.3),
    )
    db.record(
        PARENT,
        "run-manifest",
        dict(initialization=dict(optimizer_reset=True, critic_reset=False)),
    )
    db.record(
        PARENT,
        "checkpoint-index",
        dict(
            checkpoints=[
                dict(
                    job_id=PARENT,
                    run_config=req.config_hash,
                    epoch=1,
                    validation=True,
                    valid=True,
                    time="2026-01-01T05:00:00Z",
                    mean=100,
                    milestone=True,
                    secret="must_not_leak",
                ),
                dict(
                    job_id=PARENT,
                    run_config=req.config_hash,
                    epoch=2,
                    validation=True,
                    valid=False,
                    milestone=False,
                ),
            ]
        ),
    )
    db.record(
        PARENT,
        "change-points",
        [dict(status="uncertain", epoch=5, window=dict(pre=[1, 2, 3, 4, 5]))],
        lines=True,
    )
    db.record(PARENT, "scores", [])
    path, req = db.add(JOB, "nm-lh-stage-1", "aexample")
    db.record(
        JOB,
        "result",
        dict(job_id=JOB, result=dict(mean=110, latency_ms=dict(p95=0.3)), elapsed=1.5),
    )
    seed = 2**60 + 17
    db.record(
        JOB,
        "run-manifest",
        dict(
            seeds=[seed],
            results=dict(
                clean=dict(summary=dict(mean=110), stages=example_stage(seed))
            ),
        ),
    )
    db.record(
        JOB,
        "scores",
        [
            dict(
                seed=seed,
                score=110,
                ticks=1234,
                drops=22,
                termination_reason="gameover",
                actions=[1, 2, 3],
            )
        ],
    )
    obs = from_rows([(1, 1, 1.0, 1.0), (3, 1, 2.0, 1.0)], tick=0)
    scene = overlay(obs)
    loc = "replays/clean/000.json.gz"
    replay = path / loc
    replay.parent.mkdir(parents=True)
    compressed(
        replay,
        dict(
            game=dict(seed=seed),
            replay=dict(frames=[scene | dict(secret="must_not_leak")]),
            decisions=[
                dict(
                    terminated=False,
                    truncated=False,
                    drop_id=1,
                    private_rng="must_not_leak",
                )
            ],
        ),
    )
    db.record(
        JOB,
        "replay-index",
        dict(
            clean=[
                dict(
                    episode=0,
                    file=loc,
                    seed=seed,
                    sha256=hashlib.sha256(replay.read_bytes()).hexdigest(),
                )
            ]
        ),
    )
    return db


@pytest.fixture
def store(tmp_path):
    db = fixture_runs(tmp_path)
    try:
        yield db
    finally:
        db.db.close()


def test_operator_projection_hides_raw_checkpoints_and_invalid_points(store):
    head = strategy.listing(store, 1, 100)
    assert head["next_cursor"] == 2 and head["items"][0]["mean"] == 110
    assert strategy.listing(store, 1, 2)["items"][0]["id"] == PARENT
    data = strategy.details(store, PARENT)
    assert data["potential_scale"] == 0 and data["changes"][0]["pre"] == [1, 2, 3, 4, 5]
    assert len(data["points"]) == 1 and data["points"][0]["mean"] == 100
    assert "must_not_leak" not in json.dumps(data)
    record = strategy.details(store, JOB)
    assert record["games"][0]["seed"] == str(2**60 + 17)
    assert "actions" not in record["games"][0]
    assert record["job"]["training_job"] == PARENT
    assert "must_not_leak" not in json.dumps(record)
    table = record["stage_metrics"][0]
    assert table["milestones"]["W"]["eligible"] == 1
    assert table["windows"][1]["horizon"] == 32


def test_archive_projection_checks_partitions_against_registered_configs(store):
    j = "j" + "d" * 16
    key = "nm-spatial-stages-history"
    store.add(j, key)
    store.record(j, "result", dict(job_id=j, result=dict(episodes=2)))
    refs = RECIPES[key]["options"]["study"]["archive"]["refs"]
    a, b = sorted({q["config"] for q in refs})[:2]
    stats = example_stage(1)
    report = dict(
        groups=dict(historical=stats | dict(games=2)),
        by_config=[dict(stats, config=name, group="historical") for name in [a, b]],
    )
    store.record(j, "stage-metrics", report)
    details = strategy.details(store, j)
    assert details["job"]["n"] == 2 and [
        r["config"] for r in details["stage_metrics"]
    ] == [None, a, b]
    assert "must_not_leak" not in json.dumps(details)
    report["by_config"][0]["config"] = "unknown"
    store.record(j, "stage-metrics", report)
    with pytest.raises(ValueError, match="breakdown"):
        strategy.details(store, j)
    report["by_config"][0]["config"] = a
    report["groups"]["historical"]["stages"]["W"]["eligible"] = 99
    store.record(j, "stage-metrics", report)
    with pytest.raises(ValueError, match="inconsistent"):
        strategy.details(store, j)


def test_operator_replay_is_projected_and_content_addressed(store):
    result = strategy.replay(store, JOB, 0)
    assert result["count"] == 1 and len(result["frames"][0]["objects"]) == 2
    assert "must_not_leak" not in json.dumps(result)
    with pytest.raises(KeyError):
        strategy.replay(store, JOB, 1)
    with pytest.raises(KeyError):
        strategy.replay(store, PARENT, 0)
    replay = store.root / "runs" / JOB / "replays/clean/000.json.gz"
    replay.write_bytes(b"broken")
    with pytest.raises(ValueError, match="unsealed"):
        strategy.replay(store, JOB, 0)
    (store.root / "runs" / JOB / "scores.json").write_bytes(b"[]")
    with pytest.raises(ValueError, match="changed"):
        strategy.details(store, JOB)
