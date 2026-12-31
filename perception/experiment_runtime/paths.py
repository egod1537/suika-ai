import os
import subprocess
from pathlib import Path

from .contracts import safe_id

PROJECT = Path(__file__).resolve().parents[1]
REPO = PROJECT.parent
ROOT = Path(os.environ.get("SUIKA_RUNTIME", REPO / "runtime")).expanduser().resolve()
LEGACY = PROJECT / "runtime"
BLOCK = Path.home() / ".cache" / "merge-perception" / "safety-stop.json"


def init(root=ROOT):
    os.umask(0o077)
    root.mkdir(exist_ok=True, parents=True, mode=0o700)
    if root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o077:
        raise PermissionError("runtime must be owned by user and mode 0700")
    for name in ("runs", "build", "datasets", "logs", "backups"):
        p = root / name
        if p.is_symlink():
            raise ValueError("runtime symlink")
        p.mkdir(exist_ok=True, mode=0o700)
    if not (root / ".gitignore").exists():
        (root / ".gitignore").write_text("*\n", encoding="utf-8")


def revision(repo=REPO):
    return subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True, timeout=5
    ).strip()


def clean(repo=REPO):
    return not subprocess.check_output(
        ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=normal"],
        text=True,
        timeout=10,
    ).strip()


def run_dir(job, root=ROOT):
    p = root / "runs" / safe_id(job)
    if p.is_symlink():
        raise ValueError("job path is not private")
    return p


def confined(root, relative):
    if not isinstance(relative, str) or "\\" in relative or "\0" in relative:
        raise ValueError("invalid artifact")
    p = Path(relative)
    if (
        p.is_absolute()
        or not p.parts
        or any(s in ("..", ".", "") for s in relative.split("/"))
    ):
        raise ValueError("invalid relative path")
    q = root
    for s in p.parts:
        q = q / s
        if q.is_symlink():
            raise ValueError("symlink")
    if not q.resolve().is_relative_to(root.resolve()):
        raise ValueError("escape")
    return q
