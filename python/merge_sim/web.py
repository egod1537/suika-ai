"""Serve the browser interface on this computer."""

import argparse
import json
import math
import secrets
import socket
from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

from . import Simulator
from .replay import _header, check_decision, decision_row, parse

ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}
MAX_REQUEST_BYTES = 4 * 1024 * 1024
MAX_SESSIONS = 32


class ClientError(ValueError):
    def __init__(self, message, status=HTTPStatus.BAD_REQUEST):
        super().__init__(message)
        self.status = status


def read_seed(value):
    if not isinstance(value, str) or not (1 <= len(value) <= 20 and value.isascii() and value.isdecimal()):
        raise ClientError("시드는 0 이상인 정수여야 합니다.")
    seed = int(value)
    if seed >= 2**64:
        raise ClientError("시드는 18446744073709551615 이하여야 합니다.")
    return seed


class WebSession:
    def __init__(self, config, seed, opening_sequence=None):
        self.config = config
        if opening_sequence is None:
            opening_sequence = []
        if (not isinstance(opening_sequence, list) or len(opening_sequence) > 10000 or
                any(type(token) is not int or token < 0 or token >= 11 for token in opening_sequence)):
            raise ClientError("opening_sequence은 0~10 사이 정수 배열이어야 합니다.")
        self.opening_sequence = tuple(opening_sequence)
        self.env = self._new_env()
        self.seed = seed
        self.env.reset(seed)
        self.rows = None
        self.index = 0
        self.divergence = None
        self.recording = []
        self.action = None

    def _new_env(self):
        env = Simulator(self.config, debug_events=True)
        if self.opening_sequence:
            env.set_public_opening_tokens(list(self.opening_sequence))
        return env

    def reset(self, seed):
        if self.rows is not None:
            self.env = self._new_env()
        self.rows = None
        self.seed = seed
        self.rewind()

    def rewind(self):
        self.env.reset(self.seed)
        self.recording.clear()
        self.index = 0
        self.divergence = None
        self.action = None

    def load(self, text):
        env = self._new_env()
        lines = text.removeprefix("\ufeff").splitlines()
        try:
            seed, rows = parse(lines, env)
        except ValueError as error:
            if str(error) != "incompatible replay config_hash":
                raise
            env = self._new_env()
            seed, rows = parse(lines, env)
        env.reset(seed)
        self.env, self.seed, self.rows = env, seed, rows
        self.recording.clear()
        self.index = 0
        self.divergence = None
        self.action = None

    def begin(self, action, position=None):
        if self.rows is not None:
            if self.divergence or self.index >= len(self.rows):
                raise ClientError("리플레이 재생이 끝났습니다.")
            action = self.rows[self.index]["action"]
        if type(action) is not int or not 0 <= action < self.env.schema()["actions"]:
            raise ClientError("투하 위치가 범위를 벗어났습니다.")
        if position is None:
            self.env.begin_decision(action)
        else:
            if type(position) not in (int, float) or not math.isfinite(position):
                raise ClientError("투하 위치가 올바르지 않습니다.")
            self.env.begin_desktop_decision_at_position(action, float(position))
        self.action = action
        if not self.env.decision_active():
            self.complete()

    def complete(self):
        result = self.env.last_result()
        if self.rows is None:
            self.recording.append(decision_row(self.env, self.action, result))
            return
        try:
            check_decision(self.env, self.rows[self.index], result)
        except ValueError as error:
            self.divergence = str(error)
        else:
            self.index += 1

    def advance(self, count):
        for _ in range(count):
            if not self.env.decision_active():
                break
            if not self.env.tick():
                self.complete()

    def state(self):
        view = self.env.render_state()
        # An invalid physics state can still be displayed using the valid bodies.
        view["objects"] = [
            obj for obj in view["objects"]
            if all(math.isfinite(obj[key]) for key in ("x", "y", "vx", "vy", "angle"))
        ]
        view["contacts"] = [
            contact for contact in view["contacts"][-40:]
            if math.isfinite(contact["x"]) and math.isfinite(contact["y"])
        ]
        _, reward, _, _, info = self.env.last_result()
        actions = self.env.schema()["actions"]
        replay = None
        if self.rows is not None:
            replay = {
                "index": self.index,
                "total": len(self.rows),
                "next_action": self.rows[self.index]["action"] if self.index < len(self.rows) else None,
                "error": self.divergence,
            }
        return {
            **view,
            "score": str(view["score"]),
            "reward": str(reward),
            "seed": str(self.seed),
            "action_bins": actions,
            "min_x": self.env.action_position(0),
            "max_x": self.env.action_position(actions - 1),
            "active": self.env.decision_active(),
            "physics_hz": self.env.physics_hz,
            "physics_ticks": info["physics_ticks"],
            "total_ticks": info["total_physics_ticks"],
            "merge_count": info["merge_count"],
            "decision_timeout": info["decision_timeout"],
            "recorded": len(self.recording),
            "replay": replay,
        }

    def command(self, data):
        operation = data.get("command")
        if operation == "export":
            if not self.recording:
                raise ClientError("저장할 결정이 없습니다.")
            lines = [_header(self.env, self.seed), *self.recording]
            return {"text": "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in lines)}
        if operation == "reset":
            self.reset(read_seed(data.get("seed")))
        elif operation == "rewind":
            self.rewind()
        elif operation == "load":
            text = data.get("text")
            if not isinstance(text, str):
                raise ClientError("JSONL 리플레이를 선택하세요.")
            self.load(text)
        elif operation == "drop":
            self.begin(data.get("action"), data.get("position"))
        elif operation in ("tick", "step"):
            if not self.env.decision_active():
                self.begin(data.get("action"))
            if operation == "tick":
                self.advance(1)
            else:
                while self.env.decision_active():
                    self.advance(32)
        elif operation == "advance":
            count = data.get("ticks")
            if type(count) is not int or not 1 <= count <= 32:
                raise ClientError("한 요청에서 1~32틱을 실행할 수 있습니다.")
            self.advance(count)
        else:
            raise ClientError("알 수 없는 명령입니다.")
        return self.state()


class WebServer(ThreadingHTTPServer):
    def __init__(self, port, config=None, seed=42, host="127.0.0.1"):
        Simulator(config)  # Validate the config before binding the listening socket.
        root = Path(__file__).with_name("web_assets")
        self.assets = {route: ((root / file).read_bytes(), media) for route, (file, media) in ASSETS.items()}
        asset_types = {
            ".png": "image/png",
            ".svg": "image/svg+xml",
            ".ico": "image/x-icon",
            ".webmanifest": "application/manifest+json",
            ".json": "application/json",
        }
        for image in (root / "suikagame").iterdir():
            media = asset_types.get(image.suffix.lower())
            if media is None or not image.is_file():
                continue
            body = image.read_bytes()
            self.assets[f"/suikagame/{image.name}"] = (body, media)
            if image.name in {"favicon-96x96.png", "favicon.svg", "favicon.ico",
                              "apple-touch-icon.png", "site.webmanifest",
                              "web-app-manifest-192x192.png", "web-app-manifest-512x512.png"}:
                self.assets[f"/images/{image.name}"] = (body, media)
        super().__init__((host, port), RequestHandler)
        self.config = config
        self.seed = seed
        self.sessions = OrderedDict()
        self.lock = Lock()
        self.hosts = {f"127.0.0.1:{self.server_port}", f"localhost:{self.server_port}",
                      f"0.0.0.0:{self.server_port}"}

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.allow_reuse_address = False
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def dispatch(self, path, session_id, payload):
        with self.lock:
            if path == "/api/session":
                if len(self.sessions) >= MAX_SESSIONS:
                    self.sessions.popitem(last=False)
                session_id = secrets.token_urlsafe(18)
                session = WebSession(self.config, self.seed, payload.get("opening_sequence"))
                self.sessions[session_id] = session
                return {"session": session_id, "state": session.state()}
            if session_id not in self.sessions:
                raise ClientError("세션이 만료되었습니다. 페이지를 새로고침하세요.", HTTPStatus.GONE)
            self.sessions.move_to_end(session_id)
            return self.sessions[session_id].command(payload)


class RequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 15
    disable_nagle = True

    def log_message(self, *_args):
        # Animated turns send frequent requests.
        pass

    def respond(self, status, body, media):
        self.send_response(status)
        self.send_header("Content-Type", media)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; img-src 'self' data:; object-src 'none'; frame-ancestors 'none'")
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def json_reply(self, status, value):
        body = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.respond(status, body, "application/json; charset=utf-8")

    def validate_host(self):
        host = self.headers.get("Host", "").lower()
        if host not in self.server.hosts:
            raise ClientError("로컬 호스트로 접속하세요.", HTTPStatus.FORBIDDEN)
        origin = self.headers.get("Origin")
        if origin is not None and origin.lower() != f"http://{host}":
            raise ClientError("이 페이지에서 보낸 요청만 허용됩니다.", HTTPStatus.FORBIDDEN)

    def do_GET(self):
        try:
            self.validate_host()
            asset = self.server.assets.get(urlsplit(self.path).path)
            if asset is None:
                raise ClientError("페이지를 찾을 수 없습니다.", HTTPStatus.NOT_FOUND)
            self.respond(HTTPStatus.OK, *asset)
        except ClientError as error:
            self.json_reply(error.status, {"error": str(error)})

    def do_POST(self):
        try:
            self.validate_host()
            path = urlsplit(self.path).path
            if path not in ("/api/session", "/api/command"):
                raise ClientError("API 경로를 찾을 수 없습니다.", HTTPStatus.NOT_FOUND)
            if self.headers.get_content_type() != "application/json":
                raise ClientError("JSON 요청이 필요합니다.", HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_REQUEST_BYTES:
                raise ClientError("요청이 비어 있거나 크기 제한을 초과했습니다.", HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ClientError("JSON 객체가 필요합니다.")
            result = self.server.dispatch(path, self.headers.get("X-Simulator-Session"), payload)
            self.json_reply(HTTPStatus.OK, result)
        except ClientError as error:
            self.close_connection = True
            self.json_reply(error.status, {"error": str(error)})
        except (ValueError, RuntimeError, IndexError) as error:
            self.close_connection = True
            self.json_reply(HTTPStatus.BAD_REQUEST, {"error": str(error)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--seed", default="42")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("--port must be in [0, 65535]")
    try:
        with WebServer(args.port, args.config, read_seed(args.seed), args.host) as server:
            print(f"Merge Simulator at http://{args.host}:{server.server_port}", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        return
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
