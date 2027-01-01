from hashlib import sha256

import pytest

from planning.study_journal import RolloutJournal


def append(path, data):
    with path.open("ab") as f:
        f.write(data)


def test_resume_counts_only_committed_rollouts_and_preserves_tails(tmp_path):
    log = RolloutJournal(tmp_path, 1)
    epoch, cycle = [tmp_path / k for k in log.names]
    empty = log.marker()
    append(epoch, b'{"epoch":1}\n')
    append(cycle, b'{"policy_version":0}\n')
    first = log.marker()
    assert empty[epoch.name]["end"] == 0
    assert first[epoch.name]["sha"] == sha256(epoch.read_bytes()).hexdigest()
    append(epoch, b'{"incomplete":')
    append(cycle, b'{"policy_version":1}\n')
    previous = [p.read_bytes() for p in (epoch, cycle)]
    recovered = RolloutJournal(tmp_path, 2, first)
    assert recovered.marker() == first

    def archived():
        return [
            (tmp_path / "attempts" / "1" / p.name).read_bytes() for p in (epoch, cycle)
        ]

    assert archived() == previous
    append(epoch, b'{"epoch":2}\n')
    append(cycle, b'{"policy_version":1}\n')
    assert (
        recovered.marker()[cycle.name]["sha"] == sha256(cycle.read_bytes()).hexdigest()
    )
    assert epoch.read_bytes().count(b"epoch") == 2
    assert cycle.read_bytes().count(b"policy_version") == 2
    assert archived() == previous


def test_corrupt_checkpoint_or_journal_does_not_discard_any_evidence(tmp_path):
    log = RolloutJournal(tmp_path, 1)
    epoch, cycle = [tmp_path / k for k in log.names]
    append(cycle, b"one\n")
    first = log.marker()
    append(epoch, b"two\n")
    cycle.write_bytes(b"bad\n")
    for item in (first, {}, first | {cycle.name: None}):
        with pytest.raises(ValueError):
            RolloutJournal(tmp_path, 2, item)
        assert epoch.read_bytes() == b"two\n"
        assert cycle.read_bytes() == b"bad\n"
        assert not (tmp_path / "attempts").exists()
    with pytest.raises(ValueError, match="nonempty"):
        RolloutJournal(tmp_path, 1)
    cycle.write_bytes(b"\n")
    with pytest.raises(ValueError, match="incomplete"):
        RolloutJournal(tmp_path, 2, first)


def test_incomplete_lines_cannot_enter_checkpoint(tmp_path):
    log = RolloutJournal(tmp_path, 1)
    append(tmp_path / log.names[1], b"incomplete")
    with pytest.raises(ValueError, match="incomplete"):
        log.marker()
    append(tmp_path / log.names[1], b"\n")
    marker = log.marker()
    assert marker[log.names[1]]["sha"] == sha256(b"incomplete\n").hexdigest()
    restarted = RolloutJournal(tmp_path, 2, marker)
    assert restarted.marker() == marker


def test_scheduler_does_not_publish_beyond_checkpoint(tmp_path):
    import sqlite3
    from contextlib import closing
    from types import SimpleNamespace

    from experiment_runtime.scheduler import Scheduler
    from perception.data.schemas import write_json

    log = RolloutJournal(tmp_path, 1)
    epochs = tmp_path / log.names[0]
    events = []

    def receipt():
        pos = log.marker()
        write_json(
            tmp_path / "resume.json",
            dict(data=dict(epochs_end=pos[epochs.name]["end"])),
        )
        return pos

    append(epochs, b'{"epoch":1}\n')
    first = receipt()
    append(epochs, b'{"epoch":2,"bad":1}\n')
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("create table streams(job,kind,position,primary key(job,kind))")
        state = SimpleNamespace(
            db=SimpleNamespace(
                db=db, event=lambda j, k, fields, **kwargs: events.append(fields)
            )
        )

        def read():
            Scheduler.epochs(state, "j", tmp_path)

        read()
        read()
        assert len(events) == 1 and events[0]["epoch"]["value"] == 1
        log = RolloutJournal(tmp_path, 2, first)
        append(epochs, b'{"epoch":2,"good":1}\n')
        read()
        assert len(events) == 1
        receipt()
        read()
        read()
        assert len(events) == 2 and "good" in events[1] and "bad" not in events[1]
