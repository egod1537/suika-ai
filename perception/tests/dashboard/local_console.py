"""Operator-side, local-only smoke test of the served console. No job mutations.

Run from the Mac checkout with the same environment used for operator sign-in.
No listening port, remote endpoint, persistent browser profile or web launch path.
"""

import json
import os
import tempfile
import time
import uuid
from contextlib import closing
from pathlib import Path
from urllib.parse import urlsplit

from experiment_runtime.paths import BLOCK, ROOT
from experiment_runtime.store import Store
from experiment_runtime.supervisor import host
from perception.data.schemas import digest, write_json
from research_dashboard.auth import LOCAL, issue_ticket, private

PAGES = {
    "overview": "실험 개요",
    "studies": "실험 비교",
    "jobs": "작업 관리",
    "vision": "화면 인식",
    "planning": "시뮬레이션 및 MCTS",
    "policy": "정책 학습 및 평가",
    "strategy": "공간 전략 · 장기 PPO",
    "bench": "프로파일링",
    "safety": "자원 및 안전",
}
TABS = {
    "cycles": "사이클 · 전략",
    "ppo": "PPO",
    "auxiliary": "보조 학습 · 시작 상태",
    "timing": "드롭 · 대기",
    "search": "MCTS · BC",
    "camera": "화면 관측",
}


def guard(start):
    status = host()
    if (
        BLOCK.exists()
        or status["pressure"] != 1
        or status.get("disk", 0) < 30 * (1 << 30) + (64 << 20)
        or time.monotonic() - start > 55
    ):
        raise RuntimeError("review budget")
    with closing(Store(readonly=True)) as db:
        if db.ids(("preflight", "queued", "running", "pausing", "stopping"), 1):
            raise RuntimeError("use an idle interval")


def inspect(ctx, folder, start):
    from playwright.sync_api import expect

    api = LOCAL + "/api/v1/"
    auth = ctx.request.post(
        LOCAL + "/session",
        form={"ticket": issue_ticket()},
        headers={"Origin": LOCAL},
        timeout=6000,
        max_redirects=0,
    )
    if auth.status != 303:
        raise RuntimeError("local sign-in failed")
    reports = []
    errors = []
    pages = []
    external = []
    sockets = []
    calls = 0

    def on_response(reply):
        nonlocal calls
        calls += 1
        if reply.status >= 400:
            errors.append(reply.status)

    def local(route):
        r = route.request
        url = urlsplit(r.url)
        if r.method != "GET" or (url.scheme, url.netloc) != (
            "http",
            urlsplit(LOCAL).netloc,
        ):
            external.append("blocked")
            return route.abort()
        return route.continue_()

    def take(page, name, width):
        guard(start)
        page.wait_for_timeout(360)
        if page.locator("input[type=password]").count():
            raise RuntimeError("session ended")
        overflow = page.evaluate("document.documentElement.scrollWidth - innerWidth")
        path = folder / f"{name}-{width}.png"
        page.screenshot(path=str(path), animations="disabled", timeout=4500)
        reports.append(
            dict(
                name=name,
                width=width,
                overflow=overflow,
                bytes=path.stat().st_size,
                sha256=digest(path),
            )
        )

    health = ctx.request.get(api + "health", timeout=5000)
    if health.status != 200:
        raise RuntimeError("no operator session")
    try:
        ctx.route("**/*", local)
        for width in (1440, 390):
            page = ctx.new_page()
            page.set_default_timeout(6500)
            page.set_viewport_size(dict(width=width, height=900))
            page.on("response", on_response)
            page.on("pageerror", lambda _: errors.append("page"))
            page.on(
                "websocket",
                lambda ws: sockets.append(
                    urlsplit(ws.url).netloc == urlsplit(LOCAL).netloc
                ),
            )
            pages.append(page)
            page.goto(LOCAL + "/", wait_until="domcontentloaded")
            for key, title in PAGES.items():
                if width == 390 and key not in ("overview", "studies", "jobs", "strategy"):
                    continue
                page.evaluate("(k)=>{location.hash=k}", key)
                expect(page.locator("h1")).to_have_text(title, timeout=7500)
                if key == "studies":
                    expect(page.locator(".study-matrix tbody tr").first).to_be_visible(
                        timeout=5500
                    )
                take(page, key, width)
                if key == "studies" and width == 1440:
                    for slug, label in TABS.items():
                        tab = page.get_by_role("tab", name=label, exact=True)
                        tab.click()
                        expect(tab).to_have_attribute("aria-selected", "true")
                        take(page, slug, width)
            page.close()
    finally:
        for page in pages:
            if not page.is_closed():
                page.close()
        reply = ctx.request.post(
            api + "logout",
            data={},
            headers={
                "Origin": LOCAL,
                "X-CSRF-Token": health.json()["csrf"],
                "Idempotency-Key": uuid.uuid4().hex,
            },
            timeout=5000,
        )
        if (
            reply.status != 200
            or ctx.request.get(api + "experiments", timeout=5000).status != 401
        ):
            raise RuntimeError("operator logout check failed")
    return dict(
        frames=reports,
        responses=calls,
        errors=errors,
        blocked=len(external),
        local_sockets=sum(sockets),
        nonlocal_sockets=sockets.count(False),
    )


def main():
    from playwright.sync_api import sync_playwright

    os.umask(0o077)
    private(ROOT)
    start = time.monotonic()
    guard(start)
    folder = Path(tempfile.mkdtemp(dir=ROOT, prefix="console-review-"))
    print(folder.name, flush=True)
    with sync_playwright() as pw:
        chrome = pw.chromium.launch(
            channel="chrome",
            headless=True,
            timeout=8000,
            args=[
                "--disable-background-networking",
                "--renderer-process-limit=2",
                "--mute-audio",
            ],
        )
        try:
            context = chrome.new_context(
                service_workers="block", accept_downloads=False
            )
            summary = inspect(context, folder, start)
        finally:
            chrome.close()
    exceeded = [r["name"] for r in summary["frames"] if r["overflow"] > 0]
    summary.update(elapsed_s=time.monotonic() - start, overflow=exceeded)
    write_json(folder / "measurements.json", summary)
    print(json.dumps(summary | dict(frames=len(summary["frames"]))))
    if (
        exceeded
        or summary["errors"]
        or summary["blocked"]
        or summary["nonlocal_sockets"]
        or not summary["local_sockets"]
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    # Avoid exposing session values in HTTP or browser exception messages.
    try:
        main()
    except Exception as exc:
        raise SystemExit(
            "Local console review stopped (" + type(exc).__name__ + ")"
        ) from None
