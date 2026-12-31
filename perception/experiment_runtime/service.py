"""User-only Unix socket for mutations. SQLite is authoritative across restarts."""

import json
import os
import re
import signal
import socket
import time
import traceback

from pydantic import ValidationError

from perception.training.resource_guard import lock_available

from .contracts import encode
from .paths import ROOT, init
from .scheduler import Scheduler
from .store import Blocked, Conflict, Store

SOCKET = ROOT / "control.sock"


def call(action, payload=None, *, actor="cli", path=SOCKET):
    body = (
        encode(dict(action=action, payload=payload or {}, actor=actor)).encode() + b"\n"
    )
    if len(body) > 8192:
        raise ValueError("command too large")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(8)
        s.connect(str(path))
        s.sendall(body)
        result = json.loads(s.makefile("rb").readline(131072))
    if result["code"] == 409:
        raise Conflict(result["error"])
    if result["code"] == 404:
        raise KeyError("unknown job or artifact")
    if result["code"] == 503:
        raise Blocked(result["error"])
    if result["code"] != 200:
        raise ValueError(result["error"])
    return result["data"]


def answer(s, req):
    try:
        if (
            set(req) != {"action", "payload", "actor"}
            or not re.fullmatch(
                r"cli|operator|ssh-owner|owner-[0-9a-f]{12}", req["actor"]
            )
            or not isinstance(req["payload"], dict)
        ):
            raise ValueError("invalid envelope")
        if req["action"] == "ping":
            result = {"ok": True, "pid": os.getpid()}
        elif req["action"] == "backup" and req["actor"] == "cli":
            result = dict(backup=s.db.backup())
        else:
            result = s.dispatch(**req)
        return {"code": 200, "data": result}
    except Conflict as exc:
        return {"code": 409, "error": str(exc)}
    except Blocked as exc:
        return {"code": 503, "error": str(exc)}
    except KeyError:
        return {"code": 404, "error": "unknown job or artifact"}
    except (ValidationError, TypeError, ValueError):
        return {"code": 422, "error": "invalid request"}


def serve():
    init()
    lock = lock_available(ROOT / "controller.lock")
    if lock is None:
        raise RuntimeError("controller already running")
    done = False

    def stop(*_):
        nonlocal done
        done = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    store = Store()
    scheduler = Scheduler(store)
    with lock, socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
        if SOCKET.is_socket():
            SOCKET.unlink()
        server.bind(str(SOCKET))
        os.chmod(SOCKET, 0o600)
        server.listen(16)
        server.settimeout(0.35)
        last = 0
        try:
            while not done:
                if time.monotonic() - last > 0.45:
                    try:
                        scheduler.tick()
                    except Exception:
                        traceback.print_exc(limit=5)
                    last = time.monotonic()
                try:
                    conn, _ = server.accept()
                except TimeoutError:
                    continue
                with conn:
                    conn.settimeout(0.5)
                    try:
                        line = conn.makefile("rb").readline(8193)
                        if len(line) > 8192:
                            continue
                        response = answer(scheduler, json.loads(line))
                        conn.sendall(encode(response).encode() + b"\n")
                    except (ValueError, TypeError, OSError):
                        pass
        finally:
            SOCKET.unlink(missing_ok=True)
            store.close()


if __name__ == "__main__":
    serve()
