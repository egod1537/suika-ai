"""Desktop/mobile offline console smoke test. All browser inputs are isolated UI fixtures."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from playwright.sync_api import expect, sync_playwright
from test_strategy import JOB, PARENT, fixture_runs

from research_dashboard import strategy


def data_for_browser(store):
    rows = strategy.listing(store, 6, 100)
    focus = strategy.details(store, JOB)
    model = strategy.details(store, PARENT)
    model["points"] = [
        model["points"][0]
        | dict(
            epoch=i,
            added_decisions=i * 2048,
            added_drops=i * 2048,
            mean=100 + i,
            median=97 + i,
            p90=121 + i,
            mean_low=80 + i,
            mean_high=120 + i,
            entropy_normalized=0.7,
            shaping_mean=0,
            total_ticks=i * 64000,
        )
        for i in range(1, 7)
    ]
    replay = strategy.replay(store, JOB, 0)
    observed = replay["frames"][0]
    replay["count"] = 2
    replay["frames"] = [observed | dict(tick=i * 63, drop=i + 1) for i in range(2)]
    replay["timeline"] = [
        dict(
            drop_id=i + 1,
            raw_score_total=i,
            raw_score_delta=i,
            wait_ticks=0,
            shaping_delta=0.1 * i,
            merges=i,
            clears=0,
            e_before=0.5,
            terminated=i == 1,
        )
        for i in range(2)
    ]
    other = "j" + "f" * 16
    partner = focus | dict(job=focus["job"] | dict(id=other, config="nm-lh-stage-pair"))
    rows["items"].append(partner["job"])
    older = "j" + "e" * 16
    previous = model | dict(job=model["job"] | dict(id=older, config="nm-lh-older"))
    slow = previous | dict(points=[model["points"][0] | dict(mean=602)])
    return {
        "health": dict(connected=True, role="operator", auth="ssh", stop_latched=False),
        "overview": dict(
            active=[], queue=[], warnings=[], seq=1, recent=[], stale=False, counts={}
        ),
        "profiles": dict(configs=[], caps=dict(gpu=1, cpu=8)),
        "events": dict(events=[], has_more=False, first_available=0),
        "strategy": rows | dict(next_cursor=5),
        "strategy?before=5": rows | dict(items=[slow["job"]], next_cursor=None),
        "strategy/" + older: slow,
        "strategy/" + JOB: focus,
        "strategy/" + other: partner,
        "strategy/" + PARENT: model,
        "strategy/" + JOB + "/replay": replay,
        "strategy/" + other + "/replay": replay,
    }


def check(browser, dist, output, data, width):
    page = browser.new_page(viewport=dict(width=width, height=900))
    page.set_default_timeout(20000)
    issues = []
    page.on("pageerror", lambda err: issues.append(str(err)))
    page.on(
        "console",
        lambda line: (
            issues.append(line.text[:96])
            if line.type == "error" and "WebSocket" not in line.text
            else None
        ),
    )
    page.route_web_socket("**/ws/**", lambda _: None)

    def handle(route):
        target = urlsplit(route.request.url)
        path = target.path
        if target.hostname != "console.invalid" or route.request.method != "GET":
            issues.append("unexpected request")
            return route.abort()
        if path == "/":
            return route.fulfill(path=dist / "index.html")
        if (
            path.startswith("/assets/")
            and (dist / "assets" / Path(path).name).is_file()
        ):
            return route.fulfill(path=dist / "assets" / Path(path).name)
        key = path[8:] + "?" + target.query
        if path.startswith("/api/v1/") and key in data:
            return route.fulfill(json=data[key])
        if path.startswith("/api/v1/") and path[8:] in data:
            return route.fulfill(json=data[path[8:]])
        if path == "/favicon.ico":
            return route.fulfill(status=204)
        issues.append(path)
        return route.abort()

    def capture(label):
        assert page.evaluate(
            "document.documentElement.scrollWidth <= window.innerWidth+1"
        ), width
        page.screenshot(
            path=output / f"fixture-{label}-{width}.png", animations="disabled"
        )

    page.route("**/*", handle)
    page.goto("http://console.invalid/#strategy")
    expect(page.locator(".st-board")).to_have_count(1)
    page.get_by_label("생존 확인 시점").select_option("64")
    expect(page.get_by_text("수박 2개", exact=True)).to_be_visible()
    expect(page.get_by_text("64회 투하까지", exact=False)).to_be_visible()
    page.get_by_label("생존 확인 시점").scroll_into_view_if_needed()
    capture("stages")
    page.get_by_label("LH-STAGE-PAIR", exact=False).check()
    expect(page.locator(".st-board")).to_have_count(2)
    page.get_by_label("다음 관측").click()
    expect(page.locator(".st-ruler")).to_contain_text("2 / 2")
    page.locator(".st-board").first.scroll_into_view_if_needed()
    capture("replay")
    page.get_by_role("button", name="spatial-b1-pilot", exact=True).click()
    expect(page.locator(".st-figures")).to_contain_text("106")
    page.get_by_label("비교 기준", exact=True).select_option("total_ticks")
    page.get_by_label("평가 지표", exact=True).select_option("p90")
    expect(page.locator(".st-plot").first).to_contain_text("누적 물리 틱")
    page.evaluate("window.scrollTo(0,0)")
    capture("learning")
    page.get_by_role("button", name="다음", exact=True).click()
    expect(page.get_by_role("button", name="lh-older", exact=True)).to_be_visible()
    expect(page.locator(".st-figures")).to_contain_text("106")
    expect(page.get_by_role("button", name="비교 초기화")).to_be_visible()
    page.get_by_role("button", name="lh-older", exact=True).click()
    expect(page.locator(".st-figures")).to_contain_text("602")
    page.get_by_role("button", name="이전", exact=True).click()
    expect(
        page.get_by_role("button", name="spatial-b1-pilot", exact=True)
    ).to_be_visible()
    expect(page.locator(".st-figures")).to_contain_text("602")
    page.reload()
    expect(page.locator(".st-figures")).to_contain_text("602")
    page.get_by_role("button", name="현재 목록에서 선택").click()
    expect(page.locator(".st-board")).to_have_count(1)
    assert not issues, issues
    print("offline strategy", width, "OK", flush=True)
    page.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--executable", type=Path)
    parser.add_argument("--dist", type=Path, default=Path("web/dist"))
    parser.add_argument("--output", type=Path, default=Path("runtime/spatial/browser"))
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory() as path:
        db = fixture_runs(Path(path))
        data = data_for_browser(db)
        db.db.close()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=args.executable)
        try:
            for width in (1420, 412):
                check(browser, args.dist, args.output, data, width)
        finally:
            browser.close()


if __name__ == "__main__":
    main()
