"""Fail closed. Local tickets can only be minted by the Mac account via SSH."""

import hashlib
import json
import os
import re
import secrets
import stat
import time
from collections import deque
from dataclasses import dataclass

import jwt

from experiment_runtime.paths import ROOT
from perception.data.schemas import write_json

COOKIE = "research_session"
LOCAL = "http://127.0.0.1:8782"
LIFETIME = 8 * 3600


def fingerprint(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def private(path):
    if (
        path.is_symlink()
        or path.stat().st_uid != os.getuid()
        or stat.S_IMODE(path.stat().st_mode) & 0o077
    ):
        raise PermissionError("insecure operator path")


def issue_ticket(root=ROOT):
    private(root)
    if (root / "access.json").exists():
        raise PermissionError("SSH sign-in is disabled in Access mode")
    d = root / "tickets"
    d.mkdir(mode=0o700, exist_ok=True)
    private(d)
    now = time.time()
    for p in d.glob("*.json"):
        if (
            re.fullmatch("[0-9a-f]{64}\\.json", p.name)
            and not p.is_symlink()
            and p.stat().st_mtime < now - 180
        ):
            p.unlink(missing_ok=True)
    code = secrets.token_urlsafe(24)
    write_json(d / (fingerprint(code) + ".json"), dict(expires=now + 120))
    return code


@dataclass(frozen=True)
class Identity:
    role: str
    expires: float
    binding: str
    generation: str
    subject: str


class Limits:
    def __init__(self):
        self.calls = {}

    def allow(self, key, maximum=120, period=60):
        now = time.monotonic()
        q = self.calls.setdefault(key, deque(maxlen=maximum))
        while q and now - q[0] > period:
            q.popleft()
        if len(q) >= maximum:
            return False
        q.append(now)
        return True


class Auth:
    def __init__(self, root=ROOT):
        self.root = root
        self.sessions = {}
        self.config_path = root / "access.json"
        self.generation = self.signature()
        self.csrf_secret = secrets.token_hex(32)
        self.local = not self.config_path.exists()
        self.limits = Limits()
        if self.local:
            self.origin = LOCAL
            self.host = LOCAL.split("://")[1]
            return
        private(self.config_path)
        cfg = json.loads(self.config_path.read_text())
        if (
            set(cfg) != {"team", "audience", "host", "operators"}
            or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,60}", cfg["team"])
            or not re.fullmatch(r"[0-9a-f]{64}", cfg["audience"])
            or not re.fullmatch(r"suika\.[a-z0-9-]+\.[a-z]{2,20}", cfg["host"])
        ):
            raise ValueError("invalid Access configuration")
        if (
            not isinstance(cfg["operators"], list)
            or not 1 <= len(cfg["operators"]) <= 5
            or not all(
                re.fullmatch(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9.-]+", a)
                for a in cfg["operators"]
            )
        ):
            raise ValueError("owner allowlist required")
        self.host = cfg["host"]
        self.origin = "https://" + self.host
        self.issuer = f"https://{cfg['team']}.cloudflareaccess.com"
        self.audience = cfg["audience"]
        self.owners = set(k.casefold() for k in cfg["operators"])
        self.keys = jwt.PyJWKClient(
            self.issuer + "/cdn-cgi/access/certs",
            timeout=4,
            lifespan=180,
            cache_keys=False,
        )

    def signature(self):
        if self.config_path.is_symlink():
            raise PermissionError("Access symlink")
        if not self.config_path.exists():
            return "local"
        private(self.config_path)
        return hashlib.sha256(self.config_path.read_bytes()).hexdigest()

    def consume(self, code):
        if (
            not self.local
            or self.signature() != self.generation
            or not re.fullmatch(r"[A-Za-z0-9_-]{32}", code)
        ):
            return None
        d = self.root / "tickets"
        try:
            private(d)
            p = d / (fingerprint(code) + ".json")
            private(p)
            claimed = d / (fingerprint(code) + ".using")
            p.replace(claimed)
            try:
                expires = json.loads(claimed.read_bytes())["expires"]
            finally:
                claimed.unlink(missing_ok=True)
        except (ValueError, KeyError, OSError):
            return None
        now = time.time()
        if expires < now or expires > now + 121:
            return None
        self.sessions = {k: v for k, v in self.sessions.items() if v > now}
        if len(self.sessions) >= 16:
            self.sessions.pop(next(iter(self.sessions)))
        sid = secrets.token_urlsafe(32)
        self.sessions[fingerprint(sid)] = now + LIFETIME
        return sid

    def identity(self, conn):
        try:
            if (
                conn.headers.getlist("host") != [self.host]
                or self.signature() != self.generation
            ):
                return None
            if self.local:
                if any(
                    k in conn.headers
                    for k in (
                        "forwarded",
                        "x-forwarded-for",
                        "x-forwarded-host",
                        "cf-connecting-ip",
                        "cf-access-jwt-assertion",
                    )
                ):
                    return None
                if conn.client is None or conn.client.host not in ("127.0.0.1", "::1"):
                    return None
                sid = fingerprint(conn.cookies.get(COOKIE, ""))
                exp = self.sessions.get(sid, 0)
                return (
                    Identity("operator", exp, sid, self.generation, "ssh-owner")
                    if exp > time.time()
                    else None
                )
            claims = conn.headers.getlist("cf-access-jwt-assertion")
            if len(claims) != 1 or len(claims[0]) > 8192:
                return None
            token = claims[0]
            hdr = jwt.get_unverified_header(token)
            if hdr.get("alg") != "RS256" or not hdr.get("kid"):
                return None
            key = self.keys.get_signing_key_from_jwt(token)
            obj = jwt.decode(
                token,
                key.key,
                algorithms=["RS256"],
                issuer=self.issuer,
                audience=self.audience,
                options={"require": ["exp", "iss", "aud", "sub", "email", "iat"]},
            )
            if obj["email"].casefold() not in self.owners or obj.get("type") not in (
                None,
                "app",
            ):
                return None
            return Identity(
                "operator",
                float(obj["exp"]),
                fingerprint(token),
                self.generation,
                "owner-" + fingerprint(obj["sub"])[:12],
            )
        except (
            jwt.PyJWTError,
            KeyError,
            OSError,
            ValueError,
            TypeError,
            AttributeError,
        ):
            return None

    def csrf(self, identity):
        import hmac

        return hmac.digest(
            self.csrf_secret.encode(), identity.binding.encode(), "sha256"
        ).hex()

    def can_control(self, req, ident):
        return (
            ident.role == "operator"
            and req.headers.getlist("origin") == [self.origin]
            and secrets.compare_digest(
                req.headers.get("x-csrf-token", "").encode(), self.csrf(ident).encode()
            )
        )

    def revoke(self, ident):
        self.sessions.pop(ident.binding, None)
