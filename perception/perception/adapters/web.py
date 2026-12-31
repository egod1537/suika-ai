"""Passive capture of the existing local Classic site at a paused browser command boundary."""

import hashlib
import os
import socket
import stat
import threading
import time
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import yaml
from PIL import Image

from experiment_runtime.paths import PROJECT, REPO, ROOT
from perception.data.schemas import write_json

CLASSIC = REPO / "configs/steam-classic-512.json"
LAYOUT = PROJECT / "configs/web_classic.yaml"
W, H = 1920, 1080


def visual(name):
    # An optional, owner-only socket serves the existing private browser fixture.
    # Nothing fetched here is installed in the application or exposed over HTTP.
    if (
        Path(name).name != name
        or len(name) > 128
        or not name.isascii()
        or not (
            name in ("sprites.json", "llvmpipe.json")
            or name.endswith((".png", ".bc1", ".bc3"))
        )
    ):
        raise ValueError("not a visual browser resource")
    sock = ROOT / "viewer.sock"
    st = sock.lstat()
    if not stat.S_ISSOCK(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
        raise PermissionError("web fixture must belong to the operator")
    with socket.socket(socket.AF_UNIX) as client:
        client.settimeout(12)
        client.connect(str(sock))
        client.sendall(name.encode("ascii") + b"\n")
        data = client.makefile("rb").read(12 * 1024**2 + 1)
    if not 0 < len(data) <= 12 * 1024**2:
        raise ValueError("incomplete web fixture")
    return data


def browser_input(route, site, visuals):
    u = urlsplit(route.request.url)
    if u.scheme != "http" or u.netloc != site or u.path.endswith(".ogg"):
        route.abort()
    elif u.path.startswith("/classic/") and u.path not in visuals:
        name = u.path.removeprefix("/classic/")
        data = visual(name)
        mime = {".png": "image/png", ".json": "application/json"}.get(
            Path(name).suffix, "application/octet-stream"
        )
        route.fulfill(body=data, content_type=mime)
    else:
        route.continue_()


PIXELS = """async (publicOnly) => {
 const d=document.body.dataset, c=document.getElementById("board");
 const box=c.getBoundingClientRect();
 if (d.raster!=="canvas" || !document.getElementById('playfield').hidden ||
     c.width!==1920 || c.height!==1080 || box.width!==1920 || box.height!==1080 ||
     box.x!==0 || box.y!==0 || devicePixelRatio!==1 || d.muted!=="true" ||
     !document.getElementById("loading").hidden || (!publicOnly && !document.getElementById("menu").hidden))
   throw Error("Unexpected web viewport or overlay");
 const v=c.getContext("2d").getImageData(0,0,c.width,c.height).data;
 const r=await fetch("/_pixels",{method:"POST",body:new Blob([v])});
 if(!r.ok) throw Error("pixel readback rejected");
 if(publicOnly) return null;
 return [+d.renderTick,+d.simTicks,+d.simTurn];
}"""


class BrowserView:
    def __init__(self, server, page):
        self.server = server
        self.page = page
        self.session = None

    def reset(self, seed):
        if self.session is not None:
            self.page.evaluate("s=>classic.reset(s)", str(seed))
        else:
            port = self.server.server_port
            url = f"http://127.0.0.1:{port}/?manual&mute&raster=canvas&seed={int(seed)}"
            self.page.goto(url, wait_until="load")
            self.page.wait_for_function("() => !!window.classic", timeout=45000)
            # Keep the multi-megabyte readback on localhost. Interception would
            # also base64-encode every POST for transit through the CDP pipe.
            self.page.unroute_all(behavior="wait")
        self.page.evaluate("classic.time(0.15)")
        self.session = next(iter(self.server.sessions.values()))
        self.env = self.session.env
        if (
            not self.env.is_classic
            or self.env.schema()["actions"] != 512
            or not self.env.can_drop()
        ):
            raise ValueError("not a Classic 512 session")

    def aim(self, x):
        self.page.evaluate("x=>classic.aim(x)", float(x))

    def drop(self):
        self.page.evaluate("classic.drop()")

    def advance(self, ticks):
        self.page.evaluate("n=>classic.advance(n).then(()=>null)", int(ticks))

    def present(self, ticks):
        self.page.evaluate("n=>classic.present(n)", int(ticks))

    def public_rgb(self):
        """Only the visible canvas. Menus stay in the image."""
        self.server.pixels = None
        self.page.evaluate(PIXELS, True)
        data = self.server.pixels
        self.server.pixels = None
        if not data:
            raise ValueError("missing pixels")
        return np.frombuffer(data, np.uint8).reshape(H, W, 4)[:, :, :3]

    def rgb(self):
        before = self.env.state_hash()
        s = self.env.frame_state()
        self.server.pixels = None
        drawn, clock, turn = self.page.evaluate(PIXELS)
        data = self.server.pixels
        self.server.pixels = None
        if (
            before != self.env.state_hash()
            or drawn != clock
            or clock != s["total_ticks"]
            or turn != s["turn"]
            or not data
        ):
            raise ValueError("web capture synchronization failure")
        return np.frombuffer(data, np.uint8).reshape(H, W, 4)[:, :, :3]

    def verify(self):
        a = self.rgb()
        png = self.page.screenshot(type="png", full_page=False)
        actual = np.asarray(Image.open(BytesIO(png)).convert("RGB"))
        b = self.rgb()
        if not np.array_equal(a, b) or not np.array_equal(actual, b):
            raise ValueError("browser screenshot differs from readback")
        return png, hashlib.sha256(png).hexdigest()


@contextmanager
def browser():
    from merge_sim.web import RequestHandler, WebServer
    from playwright.sync_api import sync_playwright

    class Receiver(RequestHandler):
        def do_POST(self):
            if self.path != "/_pixels":
                return super().do_POST()
            expected = W * H * 4
            if (
                self.headers.get("Host") != site
                or self.headers.get("Origin") != "http://" + site
                or self.headers.get("Content-Length") != str(expected)
                or self.headers.get("Transfer-Encoding")
            ):
                self.close_connection = True
                return self.respond(403, b"", "text/plain")
            data = self.rfile.read(expected)
            if len(data) != expected:
                raise ValueError("incomplete frame")
            self.server.pixels = data
            self.respond(200, b"", "text/plain")

    with WebServer(0, CLASSIC) as server, sync_playwright() as pw:
        server.RequestHandlerClass = Receiver
        site = f"127.0.0.1:{server.server_port}"
        bg = threading.Thread(target=server.serve_forever, daemon=True)
        bg.start()
        try:
            chrome = pw.chromium.launch(
                channel="chrome",
                headless=True,
                args=[
                    "--disable-background-networking",
                    "--mute-audio",
                    "--renderer-process-limit=2",
                    "--force-color-profile=srgb",
                ],
            )
            try:
                page = chrome.new_page(
                    viewport={"width": W, "height": H},
                    device_scale_factor=1,
                    service_workers="block",
                )
                page.route("**/*", lambda r: browser_input(r, site, server.assets))
                page.on(
                    "pageerror",
                    lambda e: print("browser exception", str(e)[:160], flush=True),
                )
                yield BrowserView(server, page)
            finally:
                chrome.close()
        finally:
            server.shutdown()
            bg.join(5)


def audit(c):
    cfg = yaml.safe_load(LAYOUT.read_bytes())
    assert (cfg["viewport"], cfg["dpr"], cfg["physics_hz"], cfg["action_bins"]) == (
        [W, H],
        1,
        50,
        512,
    )
    start = time.perf_counter()
    samples = []
    hashes = []
    with browser() as view:
        c.progress("web_start", 0, 4, "decisions", force=True)
        view.reset(c.req.seed)
        env = view.env
        token = view.page.evaluate("document.body.dataset.raster")
        for k, a in enumerate([0, 511, 255, 256]):
            if c.stopping():
                raise InterruptedError
            view.aim(env.action_position(a))
            png, h = view.verify()
            hashes.append(h)
            (c.path / f"sample-{k}.png").write_bytes(png)
            view.drop()
            if (
                env.can_drop()
                or env.frame_state()["turn"] != k + 1
                or view.session.action != a
            ):
                raise ValueError("drop resolution")
            while not env.can_drop() and not env.is_finished():
                view.advance(2)
                t = time.perf_counter()
                _ = view.rgb()
                samples.append(time.perf_counter() - t)
            c.progress("web_capture", k + 1, 4, "decisions", force=True)
        if env.is_finished() or len(set(hashes)) != 4:
            raise ValueError("unexpected web trajectory")
        view.reset(c.req.seed)
        view.aim(env.action_position(0))
        if view.verify()[1] != hashes[0] or view.env.frame_state()["turn"] != 0:
            raise ValueError("web reset drift")
        info = dict(
            actions=env.schema()["actions"],
            view=token,
            frames=len(samples),
            matched=len(hashes),
            hash_unchanged=True,
            web_equal=True,
            elapsed=time.perf_counter() - start,
            capture_p50_ms=float(np.percentile(samples, 50)) * 1000,
            capture_p95_ms=float(np.percentile(samples, 95)) * 1000,
        )
        write_json(
            c.path / "audit.json",
            dict(**info, screen_sha=hashes, config=env.config_hash),
        )
        return info
