"""Install only this checkout's user agents. No privileged installation or system settings."""

import argparse
import os
import plistlib
import subprocess
import sys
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
        StandardOutPath=str(ROOT / "logs" / (role + ".log")),
        StandardErrorPath=str(ROOT / "logs" / (role + ".error.log")),
    )
    if path.is_symlink():
        raise ValueError("refusing symlink")
    if path.exists():
        old = plistlib.loads(path.read_bytes())
        if old.get("WorkingDirectory") != str(PROJECT) or old.get("Label") != agent:
            raise ValueError("service name occupied")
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
    tmp = ROOT / (role + ".plist.tmp")
    tmp.write_bytes(plistlib.dumps(values))
    tmp.replace(path)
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
    p.add_argument("role", choices=["controller", "dashboard"])
    p.add_argument("action", choices=["start", "restart", "stop"])
    args = p.parse_args()
    service(args.role, args.action)
