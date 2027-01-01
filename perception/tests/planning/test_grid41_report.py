import numpy as np
import pytest

from planning.grid41.design import PUBLIC, allocation, plan, read
from planning.grid41.release_fit import audit_collection, audit_learning
from planning.grid41.report import MODES, TEACHERS, validate


def fixture_game(tag, i, s, p):
    width, wait = MODES.get(tag, (41, 28))
    return {
        "tag": tag,
        "index": i,
        "seed": s,
        "parent": p,
        "bins": width,
        "hold": wait,
        "mean_ms": 3.4,
        "p95_ms": None if tag in TEACHERS else 4.3,
        "calls": 4150 if tag in TEACHERS else 0,
        "initial": f"init-{s}-{width}",
        "prefix": f"p-{s}",
        "final": f"f-{s}",
        "action_hash": tag,
        "token_hash": str(s),
        "changed": 0,
        "wrong_reward": 0,
        "wrong_end": 0,
        "score": 1234,
        "drops": 100,
        "ticks": 4567,
        "births": 0,
        "watermelon": 0,
        "clears": 0,
        "live_mass": 700,
        "W_live": 0,
        "WM_live": 0,
        "WW_live": 0,
        "W_held": 0,
        "WM_held": 0,
        "censored": 0,
    }


def test_complete_assignment_with_distinct_parents_and_no_teacher_calls_on_students():
    parents = [q["s"] for q in plan()["init"]]
    games = [
        fixture_game(k, i, s, p)
        for i, s in enumerate(allocation()["test"])
        for k in (*MODES, *TEACHERS)
        for p in ([0] if k in TEACHERS else parents)
    ]
    grouped = validate(games)
    assert len(games) == 2560
    assert len(grouped["teacher2"]) == 1 and len(grouped["distill4"]) == 3
    with pytest.raises(ValueError, match="incomplete"):
        validate(games[:-1])
    for changed in (
        {"calls": 2},
        {"W_held": 1},
        {"index": 2},
        {"prefix": "altered"},
        {"parent": 0},
    ):
        with pytest.raises(ValueError):
            validate([games[0] | changed, *games[1:]])
    with pytest.raises(ValueError, match="teacher budget"):
        validate([*games[:-1], games[-1] | {"calls": 30000}])


def test_no_teacher_or_epoch_replacement():
    rows = [
        {
            "split": tag,
            "index": i,
            "seed": s,
            "score": 1,
            "drops": 1,
            "ticks": 1,
            "changed": 0,
            "watermelons": 0,
            "clears": 0,
            "censored": 0,
            "calls1": 41,
            "calls2": 30,
            "calls3": 45,
            "calls4": 150,
            "wrong_reward": 0,
            "wrong_end": 0,
            "seconds": 1.0,
        }
        for tag, group in allocation().items()
        if tag != "test"
        for i, s in enumerate(group)
    ]
    assert audit_collection(rows)["train"]["calls"] == 384 * 266
    with pytest.raises(ValueError):
        audit_collection([*rows[:-1], rows[0]])
    with pytest.raises(ValueError):
        audit_collection([*rows[:-1], rows[-1] | {"calls4": 151}])
    histories = [
        {
            "id": f"d{d}-{cfg['s']}",
            "epoch": i,
            "top1": 0.2,
            "top3": 0.3,
            "seconds": 4.2,
            "objective": 1.0,
            "loss": 2.0 if i in (3, 9) else 2.1,
            "lr": 0.001,
            "n": 48,
        }
        for cfg in plan()["init"]
        for d in (2, 4)
        for i in range(1, 25)
    ]
    assert all(r["epoch"] == 3 for r in audit_learning(histories, 48).values())
    with pytest.raises(ValueError):
        audit_learning(histories[:-1], 48)
    with pytest.raises(ValueError):
        audit_learning(histories, 49)


def compare(x, y):
    if isinstance(x, dict):
        assert x.keys() == y.keys()
        for k, v in x.items():
            compare(v, y[k])
    elif isinstance(x, (float, list)):
        np.testing.assert_allclose(x, y, rtol=1e-9, atol=1e-11)
    else:
        assert x == y


def test_public_tables():
    from experiment_runtime.contracts import digest_obj
    from perception.data.schemas import digest
    from planning.grid41.release_fit import rows
    from planning.grid41.report import summarize

    path = PUBLIC / "grid41-models.json"
    if not path.exists():
        assert not (PUBLIC / "grid41-test.json").exists()
        return
    data = read(path)
    assert data["selection"] == digest_obj(data["models"])
    assert len(data["models"]["policies"]) == 6
    assert digest(PUBLIC / "grid41-learning.csv") == data["learning_csv"]
    assert digest(PUBLIC / "grid41-collection.csv") == data["collection_csv"]
    sizes = audit_collection(rows(PUBLIC / "grid41-collection.csv"))
    compare(sizes, data["training"])
    compare(
        audit_learning(
            rows(PUBLIC / "grid41-learning.csv"), sizes["validation"]["drops"]
        ),
        data["best"],
    )
    results = PUBLIC / "grid41-test.json"
    if results.exists():
        record = read(results)
        assert record["students"] == data["selection"]
        assert digest(results.with_suffix(".csv")) == record["rows_sha256"]
        for key, value in summarize(rows(results.with_suffix(".csv"))).items():
            compare(value, record[key])


def test_opposing_labels_only_count_opportunities_to_imitate_depth():
    from planning.grid41.imitation_audit import counts

    two = np.array([1, 2, 2, 3])
    four = np.array([1, 4, 3, 3])
    student2 = np.array([1, 2, 4, 3])
    student4 = np.array([1, 4, 3, 5])
    risk = np.zeros((4, 41), bool)
    risk[3, 5] = True
    a, b = counts(two, four, student2, student4, risk)
    assert a["changed"] == b["changed"] == 2
    assert a["two_at_change"] == 1 and a["four_at_change"] == 0
    assert b["four_at_change"] == 2 and b["warning"] == 1
    assert a["same_pick"] == b["same_pick"] == 3
    risk[1, 2] = True
    with pytest.raises(ValueError, match="live action"):
        list(counts(two, four, student2, student4, risk))


def test_forecast_disagreement_and_terminal_misses():
    from planning.grid41.forecast_audit import common, intervals

    basis = {
        "before": "b",
        "current": 4,
        "next": 1,
        "one": [0.3] * 41,
        "two": 0,
        "a": 0,
        "deep": [[0, 1, 2.0, 2.0]],
        "score": 4,
        "predicted_points": 4,
        "predicted_end": False,
        "tick": 50,
    }
    a = [basis, basis | {"tick": 100, "score": 8}]
    b = [basis, basis | {"tick": 101, "score": 6, "a": 1, "deep": [[0, 1, 2.0, 2.1]]}]
    assert common(a, b) == 2
    assert common(a, a) == 0
    with pytest.raises(ValueError, match="different initial"):
        common(a, [basis | {"two": 1}])
    record = intervals({"turns": b, "end": "danger_line"})[0]
    assert record["missed"] == 1 and record["safe_live"] == 1 and record["changes"] == 1
    assert intervals({"turns": b, "end": "max_turns"})[0]["missed"] == 0
    c = intervals(
        {
            "turns": [basis] * 32 + [basis | {"predicted_end": True}],
            "end": "danger_line",
        }
    )
    assert c[0]["drops"] == 32 and c[512]["caught"] == 1


@pytest.mark.parametrize("name", ["imitation", "forecast"])
def test_published_action_audits(name):
    from perception.data.schemas import digest
    from planning.grid41 import forecast_audit, imitation_audit
    from planning.grid41.release_fit import rows

    src = PUBLIC / f"grid41-{name}.json"
    if not src.exists():
        assert not (PUBLIC / "grid41-test.json").exists()
        return
    meta = read(src)
    impl = imitation_audit if name == "imitation" else forecast_audit
    assert meta["rows_sha256"] == digest(src.with_suffix(".csv"))
    values = impl.aggregate(rows(src.with_suffix(".csv")))
    for k, v in values.items():
        assert meta[k] == v
