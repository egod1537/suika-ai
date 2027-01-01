"""Resume a sealed dataset over authenticated SFTP. Remote side uses the same Git SHA."""

import argparse
import getpass
import json
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath

from perception.data.schemas import digest
from perception.data.validate import validate
from perception.locking import exclusive

GIB = 1024**3


def revision():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def safe_parts(path):
    if (
        not re.fullmatch(r"[A-Za-z0-9_./-]+", path)
        or path.startswith("/")
        or any(part in ("", ".", "..") for part in path.split("/"))
    ):
        raise ValueError("unsafe path")
    return path


def receive(name, sha, commit, size, publish=False, *, root=Path("runtime")):
    if not re.fullmatch(r"[0-9a-f]{64}", sha) or not re.fullmatch(
        r"[A-Za-z0-9_-]{1,64}", name
    ):
        raise ValueError("invalid dataset or hash")
    if commit != revision():
        raise RuntimeError("code revision mismatch")
    if sys.platform == "darwin":
        from perception.training.resource_guard import host_sample

        if host_sample(root if root.exists() else Path("."))["pressure"] != 1:
            raise RuntimeError("Mac pressure outside transfer budget")
    dest = root / "data" / name
    stage = root / "incoming" / sha
    with exclusive(root / "incoming" / (sha + ".lock")):
        if dest.exists():
            if digest(dest / "manifest.json") != sha:
                raise FileExistsError("immutable dataset name collision")
            return {"published": True, "result": validate(dest), "commit": commit}
        dest.parent.mkdir(exist_ok=True, parents=True)
        for folder in (stage, stage / "splits", stage / "shards"):
            if folder.is_symlink():
                raise ValueError("unsafe staging link")
            folder.mkdir(exist_ok=True)
        files = {}
        for f in stage.rglob("*"):
            if f.is_symlink():
                raise ValueError("unexpected staging link")
            if f.is_file():
                files[f.relative_to(stage).as_posix()] = [f.stat().st_size, digest(f)]
        required = max(0, size - sum(n for n, _ in files.values()))
        if (
            size < 0
            or shutil.disk_usage(root).free < 20 * GIB + required + 512 * 1024**2
        ):
            raise RuntimeError("low_disk")
        if not publish:
            return {"published": False, "files": files, "commit": commit}
        if digest(stage / "manifest.json") != sha:
            raise ValueError("untrusted staged manifest")
        expected = set(
            json.loads((stage / "manifest.json").read_bytes())["checksums"]
        ) | {"manifest.json", "SEALED"}
        if set(files) != expected:
            raise ValueError("unverified staging contents")
        result = validate(stage)
        if result["hash"] != sha or dest.exists():
            raise ValueError("snapshot changed before publication")
        stage.rename(dest)
        return {"published": True, "result": result, "commit": commit}


def remote(client, cmd):
    channel = client.get_transport().open_session(timeout=15)
    channel.settimeout(900)
    channel.set_combine_stderr(True)
    channel.exec_command(cmd)
    channel.shutdown_write()
    data = bytearray()
    while block := channel.recv(65536):
        data.extend(block)
    code = channel.recv_exit_status()
    channel.close()
    if code:
        raise RuntimeError(
            f"remote validation failed ({code}) {data[-512:].decode(errors='replace')}"
        )
    return json.loads(data)


def sync(client, sftp, options, log):
    start = time.perf_counter()
    dataset = Path(options["dataset"])
    repo = safe_parts(options["repo"])
    name = dataset.name
    commit = revision()
    local = validate(dataset)
    sha = local["hash"]
    hashes = json.loads((dataset / "manifest.json").read_bytes())["checksums"]
    hashes.update({"manifest.json": sha, "SEALED": digest(dataset / "SEALED")})
    total = sum((dataset / safe_parts(n)).stat().st_size for n in hashes)
    home = PurePosixPath(sftp.normalize("."))
    base = home / repo / "perception"
    stage = base / "runtime" / "incoming" / sha
    cmd = (
        "cd "
        + shlex.quote(str(base))
        + " && "
        + shlex.join(
            [
                ".venv/bin/python",
                "scripts/sync_dataset.py",
                "--receive",
                name,
                sha,
                commit,
                str(total),
            ]
        )
    )
    existing = remote(client, cmd)
    sent = resumed = 0
    if not existing["published"]:
        files = existing["files"]
        for index, (rel, checksum) in enumerate(hashes.items()):
            path = dataset / rel
            n = path.stat().st_size
            dst = str(stage / rel)
            if files.get(rel) == [n, checksum]:
                continue
            offset, prefix = files.get(rel + ".partial", (0, None))
            if 0 < offset <= n:
                import hashlib

                with path.open("rb") as f:
                    if hashlib.sha256(f.read(offset)).hexdigest() != prefix:
                        offset = 0
            else:
                offset = 0
            resumed += offset
            if rel in files:
                # Only the transfer's own unpublished staging files can be replaced.
                sftp.remove(dst)
            with (
                path.open("rb") as src,
                sftp.open(dst + ".partial", "ab" if offset else "wb") as sink,
            ):
                src.seek(offset)
                sink.set_pipelined(True)
                while chunk := src.read(256 * 1024):
                    sink.write(chunk)
                    sent += len(chunk)
            if sftp.stat(dst + ".partial").st_size != n:
                raise IOError("incomplete staged transfer")
            sftp.rename(dst + ".partial", dst)
            if index % 50 == 0:
                print(
                    json.dumps({"sent": sent, "total": total, "files": index + 1}),
                    file=log,
                    flush=True,
                )
        existing = remote(client, cmd + " --publish")
    if existing["commit"] != commit or existing["result"]["hash"] != sha:
        raise ValueError("snapshot or code differs at destination")
    receipt = dict(
        dataset=name,
        commit=commit,
        sha256=sha,
        bytes=total,
        sent=sent,
        resumed=resumed,
        skipped=total - sent - resumed,
        elapsed=time.perf_counter() - start,
        verified=True,
        windows=local["windows"],
    )
    print(json.dumps(receipt), file=log, flush=True)
    return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset")
    parser.add_argument("--host")
    parser.add_argument("--user")
    parser.add_argument(
        "--prompt",
        action="store_true",
        help="prompt interactively instead of using SSH keys",
    )
    parser.add_argument("--repo")
    parser.add_argument("--receive", nargs=4, help=argparse.SUPPRESS)
    parser.add_argument("--publish", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.receive:
        name, sha, commit, size = args.receive
        print(json.dumps(receive(name, sha, commit, int(size), args.publish)))
        return
    if not args.dataset or not args.host or not args.repo:
        parser.error("specify --dataset, --host and a home-relative --repo")
    import paramiko

    with paramiko.SSHClient() as client:
        client.load_host_keys(str(Path.home() / ".ssh" / "known_hosts"))
        client.set_missing_host_key_policy(paramiko.RejectPolicy())
        if args.prompt:
            if not sys.stdin.isatty():
                raise RuntimeError("interactive terminal required")
            client.connect(
                args.host,
                username=args.user,
                password=getpass.getpass(),
                allow_agent=False,
                look_for_keys=False,
                timeout=15,
            )
        else:
            client.connect(args.host, username=args.user, timeout=15)
        with client.open_sftp() as sftp:
            sftp.get_channel().settimeout(90)
            sync(client, sftp, vars(args), sys.stdout)


if __name__ == "__main__":
    main()
