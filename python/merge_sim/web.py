"""Serve the browser interface on this computer."""

import argparse
import json
import secrets
import socket
from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

from . import Simulator, _default_config
from .web_session import ClientError, WebSession, read_seed

ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}
MAX_REQUEST_BYTES = 4 * 1024 * 1024
MAX_SESSIONS = 32


class WebServer(ThreadingHTTPServer):
    def __init__(self, port, config=None, seed=42, host="127.0.0.1", *, public_port=None):
        classic = Simulator(config).is_classic
        root = Path(__file__).with_name("web_assets")
        self.assets = {route: ((root / file).read_bytes(), media) for route, (file, media) in ASSETS.items()}
        asset_types = {
            ".png": "image/png",
            ".svg": "image/svg+xml",
            ".ico": "image/x-icon",
            ".webmanifest": "application/manifest+json",
            ".json": "application/json",
            ".ogg": "audio/ogg",
            ".bc1": "application/octet-stream",
            ".bc3": "application/octet-stream",
        }
        if classic:
            self.assets["/tools"] = self.assets["/"]
            self.assets["/"] = ((root / "classic.html").read_bytes(), "text/html; charset=utf-8")
            self.assets["/classic.css"] = ((root / "classic.css").read_bytes(), "text/css; charset=utf-8")
            for file in root.glob("classic*.js"):
                self.assets[f"/{file.name}"] = (file.read_bytes(), "text/javascript; charset=utf-8")
            for file in (root / "classic").iterdir():
                media = asset_types.get(file.suffix.lower())
                if media is not None and file.is_file():
                    self.assets[f"/classic/{file.name}"] = (file.read_bytes(), media)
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
        steam_root = root / "steam_classic"
        if steam_root.is_dir():
            for image in steam_root.iterdir():
                media = asset_types.get(image.suffix.lower())
                if media is not None and image.is_file():
                    self.assets[f"/steam_classic/{image.name}"] = (image.read_bytes(), media)
        super().__init__((host, port), RequestHandler)
        self.config = config
        self.seed = 42 if seed is None and not classic else seed
        self.sessions = OrderedDict()
        self.lock = Lock()
        self.hosts = {f"127.0.0.1:{self.server_port}", f"localhost:{self.server_port}",
                      f"0.0.0.0:{self.server_port}"}
        if public_port is not None:
            self.hosts.update({f"localhost:{public_port}", f"127.0.0.1:{public_port}"})

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.allow_reuse_address = False
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def dispatch(self, path, session_id, payload):
        with self.lock:
            if path == "/api/session":
                session_id = secrets.token_urlsafe(18)
                seed = read_seed(payload["seed"]) if "seed" in payload else self.seed
                if seed is None:
                    seed = secrets.randbits(32)
                session = WebSession(self.config, seed, payload.get("opening_sequence"))
                if len(self.sessions) >= MAX_SESSIONS:
                    self.sessions.popitem(last=False)
                self.sessions[session_id] = session
                return {"session": session_id, "state": session.state()}
            if session_id not in self.sessions:
                raise ClientError("세션이 만료되었습니다. 페이지를 새로고침하세요.", HTTPStatus.GONE)
            self.sessions.move_to_end(session_id)
            return self.sessions[session_id].command(payload)


class RequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 15
    # Keep small JSON responses and their headers in a single write. With
    # Docker's TCP forwarding a delayed ACK can otherwise cost two ticks.
    wbufsize = 16 * 1024
    disable_nagle_algorithm = True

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
            self.wfile.flush()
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


def classic_main():
    main("steam-classic-512.json")


def main(default_config="web-desktop.json"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=_default_config.with_name(default_config),
                        help=f"Simulator configuration (default: packaged {default_config})")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--public-port", type=int, help="Also accept localhost on a mapped Docker port")
    parser.add_argument("--seed", help="Initial session seed (Classic defaults to a fresh seed per tab)")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("--port must be in [0, 65535]")
    try:
        seed = read_seed(args.seed) if args.seed is not None else None
        with WebServer(args.port, args.config, seed, args.host,
                       public_port=args.public_port) as server:
            print(f"Merge Simulator at http://{args.host}:{server.server_port}", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        return
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
