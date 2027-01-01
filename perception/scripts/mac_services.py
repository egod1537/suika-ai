"""Install only this checkout's user agents. No privileged installation or system settings."""

import argparse
import os
import plistlib
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from experiment_runtime.paths import PROJECT, ROOT, init


def service(role, action):
    if sys.platform != "darwin":
        raise RuntimeError("macOS required")
    init()
    agent = "local.merge.research." + role
    path = Path.home() / "Library/LaunchAgents" / (agent + ".plist")
    domain = f"gui/{os.getuid()}"
    command = [str(PROJECT / ".venv/bin/python"), "-m"] + (
        ["experiment_runtime", "serve"]
        if role == "controller"
        else ["research_dashboard"]
    )
    if role == "public":
        # This service has no operator routes or ticket handling. A staged,
        # immutable release can also be used while the trainer is running.
        viewer = Path(__file__).resolve().parents[1] / "research_dashboard/public.py"
        command = [str(PROJECT / ".venv/bin/python"), "-I", str(viewer)]
    if role == "tunnel":
        binary = shutil.which("cloudflared")
        config = ROOT / "public-ingress" / "config.yml"
        if not binary or (
            action != "stop"
            and (
                not config.is_file()
                or config.is_symlink()
                or config.stat().st_mode & 0o077
            )
        ):
            raise RuntimeError("private tunnel configuration required")
        command = [binary, "tunnel", "--config", str(config), "--no-autoupdate", "run"]
    logs = ROOT / "logs"
    if ROOT.is_relative_to(Path("/Volumes")) and role != "tunnel":
        logs = Path.home() / "Library" / "Logs" / "Suika-AI"
        logs.mkdir(mode=0o700, parents=True, exist_ok=True)
        if (
            logs.is_symlink()
            or logs.stat().st_uid != os.getuid()
            or logs.stat().st_mode & 0o077
        ):
            raise PermissionError("service log directory must be private")
    values = dict(
        Label=agent,
        ProgramArguments=command,
        WorkingDirectory=str(PROJECT),
        EnvironmentVariables=dict(
            SUIKA_RUNTIME=str(ROOT),
            PATH=f"{Path.home()}/.local/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin",
            PYTHONUNBUFFERED="1",
        ),
        RunAtLoad=True,
        KeepAlive=True,
        ThrottleInterval=15,
        Umask=0o077,
        StandardOutPath=str(logs / (role + ".log")),
        StandardErrorPath=str(logs / (role + ".error.log")),
    )
    if role == "tunnel":
        tunnel_log = ROOT / "public-ingress"
        values.update(
            StandardOutPath=str(tunnel_log / "out.log"),
            StandardErrorPath=str(tunnel_log / "err.log"),
        )
    if path.is_symlink():
        raise ValueError("refusing symlink")
    if path.exists():
        old = plistlib.loads(path.read_bytes())
        if old.get("WorkingDirectory") != str(PROJECT) or old.get("Label") != agent:
            raise ValueError("service name occupied")
        if role == "controller":
            previous = old.get("EnvironmentVariables", {}).get("SUIKA_PREVIOUS_PROJECT")
            if previous:
                values["EnvironmentVariables"]["SUIKA_PREVIOUS_PROJECT"] = previous
    loaded = (
        subprocess.run(
            ["launchctl", "print", domain + "/" + agent],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode
        == 0
    )
    if loaded and not path.exists():
        raise ValueError("service name occupied")
    if action in ("restart", "stop") and loaded:
        subprocess.run(["launchctl", "bootout", domain + "/" + agent], check=True)
        loaded = False
    if action == "stop" or loaded:
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    # The runtime can live on an external SSD. Rename on the LaunchAgents volume.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(plistlib.dumps(values))
    try:
        Path(tmp.name).replace(path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    # bootout returns before launchd has fully retired the previous label.
    for delay in (0.15, 0.4, 1, 2, 3):
        time.sleep(delay)
        proc = subprocess.run(
            ["launchctl", "bootstrap", domain, str(path)], capture_output=True
        )
        if proc.returncode == 0:
            return
        if proc.returncode != 5:
            break
    raise RuntimeError(f"launchd bootstrap failed ({proc.returncode})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("role", choices=["controller", "dashboard", "public", "tunnel"])
    p.add_argument("action", choices=["start", "restart", "stop"])
    args = p.parse_args()
    service(args.role, args.action)
