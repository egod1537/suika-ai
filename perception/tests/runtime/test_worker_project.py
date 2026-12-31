import os
import subprocess
from types import SimpleNamespace

import pytest

from experiment_runtime import supervisor as sup
from experiment_runtime.contracts import Selection
from experiment_runtime.profiles import plan


@pytest.fixture
def pinned(tmp_path, monkeypatch):
    req = plan(
        Selection(config_id="nm-a00-long", idempotency_key="pinned"),
        "cli",
        "a" * 40,
        "jold",
    )
    current = tmp_path / "current" / "perception"
    old = tmp_path / "old" / "perception"
    for project in (current, old):
        (project / ".venv/bin").mkdir(parents=True)
        (project / ".venv/bin/python").touch()
        (project / "uv.lock").write_bytes(b"same")
    monkeypatch.setattr(sup, "PROJECT", current)
    monkeypatch.setattr(sup, "ROOT", tmp_path)
    monkeypatch.setattr(
        sup, "revision", lambda repo=None: "a" * 40 if repo == old.parent else "b" * 40
    )
    monkeypatch.setenv("SUIKA_PREVIOUS_PROJECT", str(old))
    monkeypatch.setenv("SUIKA_RUNTIME", str(tmp_path))
    entry = (
        b"worktree "
        + os.fsencode(old.parent)
        + b"\0HEAD "
        + b"a" * 40
        + b"\0detached\0\0"
    )
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: entry)
    return req, old, entry


def test_worker_project_is_scoped_to_registered_ppo(pinned, monkeypatch):
    req, old, entry = pinned
    assert sup.worker_project(req) == old
    for change in (
        dict(job_type="test"),
        dict(git_commit="b" * 40),
        dict(git_commit="c" * 40),
    ):
        assert sup.worker_project(req.model_copy(update=change)) == sup.PROJECT
    for change in (
        b"",
        entry.replace(b"detached", b"branch refs/heads/main"),
        entry.replace(b"old", b"other"),
    ):
        monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: change)
        assert sup.worker_project(req) == sup.PROJECT


def test_worker_project_requires_same_lock_and_storage(pinned, monkeypatch):
    req, old, _ = pinned
    (old / "uv.lock").write_bytes(b"other")
    assert sup.worker_project(req) == sup.PROJECT
    (old / "uv.lock").write_bytes(b"same")
    monkeypatch.delenv("SUIKA_RUNTIME")
    assert sup.worker_project(req) == sup.PROJECT
    monkeypatch.setenv("SUIKA_RUNTIME", str(old))
    assert sup.worker_project(req) == sup.PROJECT
    monkeypatch.setenv("SUIKA_RUNTIME", str(sup.ROOT))
    monkeypatch.delenv("SUIKA_PREVIOUS_PROJECT")
    assert sup.worker_project(req) == sup.PROJECT


def test_preflight_rechecks_checkout_and_recipe(pinned, monkeypatch):
    req, old, _ = pinned
    monkeypatch.setattr(sup.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(sup.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(sup, "clean", lambda repo: repo != old.parent)
    assert sup.preflight(req, [], None, project=old) == "revision_mismatch"
    monkeypatch.setattr(sup, "clean", lambda repo: True)
    changed = req.model_copy(update={"config_hash": "0" * 64})
    assert sup.preflight(changed, [], None, project=old) == "revision_mismatch"
    assert sup.preflight(req, [], None, project=sup.PROJECT) == "revision_mismatch"


def test_worker_uses_pinned_interpreter_and_module_paths(pinned, tmp_path, monkeypatch):
    req, old, _ = pinned
    seen = {}

    def spawn(args, **kwargs):
        seen.update(args=args, **kwargs)
        return SimpleNamespace(pid=123)

    monkeypatch.setattr(subprocess, "Popen", spawn)
    monkeypatch.setattr(
        sup.psutil, "Process", lambda pid: SimpleNamespace(create_time=lambda: 10)
    )
    sup.launch(req, tmp_path, project=sup.worker_project(req))
    assert seen["cwd"] == old
    assert seen["args"][3] == str(old / ".venv/bin/python")
    env = seen["env"]
    assert env["SUIKA_RUNTIME"] == str(tmp_path)
    assert "SUIKA_PREVIOUS_PROJECT" not in env
    assert env["PYTHONPATH"].split(os.pathsep) == [
        str(old),
        str(tmp_path / "build/core/native"),
        str(old.parent / "python"),
    ]
