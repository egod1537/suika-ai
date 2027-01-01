"""Check the integrity and scope of the private results transfer."""

import json
import sqlite3
from zipfile import ZipFile

import pytest

from perception.data.schemas import digest
from planning.long_horizon.evidence import capture, unpack

J = "j" + "0" * 16


def store(path):
    db = sqlite3.connect(path / "jobs.sqlite3")
    db.executescript("""
        create table requests(id text,body text);
        create table jobs(id text,state text);
        create table artifacts(id text,kind text,path text,hash text,bytes int,job text);
    """)
    req = dict(
        job_id=J, config_id="nm-lh-c", config_hash="h", seed=101041, git_commit="a" * 40
    )
    db.execute("insert into requests values (?,?)", (J, json.dumps(req)))
    db.execute("insert into jobs values (?,?)", (J, "succeeded"))
    base = path / "runs" / J
    base.mkdir(parents=True)
    for k, name in (
        ("manifest", "manifest.json"),
        ("result", "result.json"),
        ("latest", "latest.pt"),
    ):
        f = base / name
        f.write_text("{}")
        db.execute(
            "insert into artifacts values(?,?,?,?,?,?)",
            ("a" + k, k, name, digest(f), f.stat().st_size, J),
        )
    db.commit()
    db.close()
    return base


def test_bundle_receipts_and_replay_safe_paths(tmp_path):
    folder = store(tmp_path)
    archive = capture(tmp_path, "fixture", [J])
    assert capture(tmp_path, "fixture", [J]) == archive
    out = tmp_path / "copy"
    with pytest.raises(ValueError, match="checksum"):
        unpack(archive, out, "0" * 64)
    assert unpack(archive, out, digest(archive)) == [J]
    assert not (out / J / "latest.pt").exists()
    assert (
        json.loads((out / J / "evidence.json").read_bytes())["artifacts"]["latest"][
            "id"
        ]
        == "alatest"
    )
    (out / J / "result.json").write_bytes(b"conflict")
    with pytest.raises(ValueError, match="conflicting"):
        unpack(archive, out, digest(archive))
    (folder / "manifest.json").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="changed evidence"):
        capture(tmp_path, "changed", [J])
    with pytest.raises(ValueError):
        capture(tmp_path, "../invalid", [J])
    with ZipFile(tmp_path / "x.zip", "w") as src:
        src.writestr(
            "index.json",
            json.dumps(
                {J: dict(job=J, config="nm-lh-a", files={"../unsafe.json": "x"})}
            ),
        )
    with pytest.raises(ValueError, match="path"):
        unpack(tmp_path / "x.zip", out, digest(tmp_path / "x.zip"))
