"""Offline review of the production console. No server, credentials or mutations."""

import argparse
import json
from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import expect, sync_playwright


def fixtures(i, name):
    c = dict(
        phase="pilot",
        kind="ppo",
        split="val",
        cohort="one",
        eval_seed=20,
        target=12,
        model="surface",
        feature="F1",
        encoder="existing",
        action="fixed_drop",
        reward="R0",
        strategy="S0",
        auxiliary="H0",
        observation="oracle",
        diff={"ppo.horizon": 256} if i else {},
        budget=51200,
    )
    return dict(
        id="j" + str(i) * 16,
        seed=41,
        name="nm-" + name + "-pilot",
        seq=i + 1,
        state="succeeded",
        stage="done",
        created="2026-12-31T08:00:00Z",
        git="123456789",
        hash="a" * 64,
        workers=4,
        wall_cap=1800,
        elapsed=60,
        verified=True,
        actor="a" + str(i) * 24,
        dependencies=[],
        train=dict(decisions=51200, samples_s=720 + i, total_ticks=123456, kl=0.01),
        evaluation=dict(
            n=12,
            mean_score=1200,
            median_score=1200 + 100 * i,
            score_q1=998,
            score_q3=1442,
            mean_drops=140,
            complete_rate=1,
            illegal=0,
            p95_ms=0.8 + i * 0.4,
            success_rate=0,
            failed_cycles=12,
        ),
        config=c,
    )


def run(browser, folder, width, scenario):
    page = browser.new_page(viewport={"width": width, "height": 870})
    failures = []
    page.on("pageerror", lambda exc: failures.append(str(exc)))
    dist = Path(__file__).resolve().parents[2] / "web" / "dist"
    jobs = (
        [fixtures(i, k) for i, k in enumerate(("a00", "w01a", "r01", "s01"))]
        if scenario != "empty"
        else []
    )
    if jobs:
        jobs[-1]["config"].update(split="test_locked", cohort="two")
        trial = fixtures(4, "screen")
        trial.update(
            source_name="nm-t01-pilot",
            source_seed=73,
            actor=None,
            train={},
            evaluation=dict(
                windows=360,
                eligible=320,
                coverage=320 / 360,
                identical=0.53125,
                wait_flip=0.125,
            ),
        )
        trial["config"].update(
            kind="response", observation="estimated", cohort="screen", within_world=0.15
        )
        jobs.append(trial)
        for item in jobs:
            item["seq"] += 100
    fake = {
        "health": dict(connected=True, role="operator", auth="ssh", stop_latched=False),
        "overview": dict(
            active=[],
            queue=[],
            warnings=[],
            seq=1,
            recent=[],
            stale=scenario == "stale",
            counts={},
        ),
        "profiles": dict(configs=[], caps={"gpu": 1, "cpu": 8}),
        "events": dict(events=[], has_more=False, first_available=0),
        "experiments": dict(items=jobs, cursor=105, more=False, truncated=bool(jobs)),
    }

    def handle(route):
        target = urlsplit(route.request.url)
        if route.request.method != "GET" or target.hostname != "console.invalid":
            failures.append("unexpected request")
            return route.abort()
        path = target.path
        if path.startswith("/api/v1/"):
            key = path[len("/api/v1/") :]
            if key == "experiments" and scenario == "error":
                return route.fulfill(status=503, json={"detail": "offline"})
            if key == "experiments" and "before=101" in target.query:
                earlier = []
                for i in range(1, 80):
                    row = fixtures(i, "c02")
                    row.update(id=f"j{i:016x}", seq=i, name="nm-c02-confirm")
                    row["config"].update(
                        phase="confirm", cohort="old", diff={"model.curriculum": "C2"}
                    )
                    row["train"].update(
                        probability_empty=0.7, curriculum_level=2, starts_mid=34
                    )
                    earlier.append(row)
                return route.fulfill(
                    json=dict(items=earlier, cursor=79, more=False, truncated=False)
                )
            if key == "experiments" and "since=105" in target.query:
                return route.fulfill(json=fake[key] | dict(items=[]))
            return route.fulfill(json=fake.get(key, {}))
        if path == "/":
            return route.fulfill(path=dist / "index.html")
        if (
            path.startswith("/assets/")
            and (dist / "assets" / Path(path).name).is_file()
        ):
            return route.fulfill(path=dist / "assets" / Path(path).name)
        return route.fulfill(status=404)

    page.route("**/*", handle)
    page.route_web_socket("**/ws/v1/events*", lambda _: None)
    page.goto("https://console.invalid/#studies")
    expect(page.locator("h1")).to_have_text("실험 비교")
    if scenario == "empty":
        expect(page.get_by_text("조건에 맞는 실험이 없습니다.")).to_be_visible()
    elif scenario == "error":
        expect(page.get_by_role("alert")).to_contain_text("503")
    else:
        if scenario == "stale":
            expect(page.get_by_text("갱신 지연", exact=True)).to_be_visible()
        expect(page.locator(".study-matrix tbody tr")).to_have_count(5)
        page.get_by_role("tab", name="화면 관측").click()
        expect(page.locator(".study-matrix tbody tr")).to_have_count(1)
        for part in ["T01-PILOT", "73", "88.9", "12.5"]:
            expect(page.locator(".study-matrix")).to_contain_text(part)
        page.get_by_role("tab", name="검증").click()
        page.get_by_label("동일 평가 조건").select_option("two")
        expect(page.get_by_role("button", name="중앙값")).to_be_disabled()
        page.get_by_label("동일 평가 조건").select_option("one")
        expect(page.locator(".study-matrix tbody tr")).to_have_count(3)
        page.get_by_role("button", name="중앙값").click()
        expect(page.locator(".study-matrix tbody tr").first).to_contain_text("R01")
        expect(page.locator(".study-chart svg")).to_be_visible()
        page.get_by_role("tab", name="검증").focus()
        page.keyboard.press("ArrowRight")
        expect(page.get_by_role("tab", name="사이클 · 전략")).to_be_focused()
        page.keyboard.press("Enter")
        expect(page.locator(".study-matrix")).to_contain_text("소거/1k")
        page.get_by_role("tab", name="PPO", exact=True).click()
        expect(page.locator(".study-matrix")).to_contain_text("기울기")
        page.get_by_role("tab", name="검증").click()
        assert page.locator(".study-scroll").evaluate("x=>x.scrollWidth>=x.clientWidth")
        page.get_by_role("button", name="초기화", exact=True).click()
        page.get_by_role("button", name="이전 실험 불러오기").click()
        expect(page.locator(".study-matrix tbody tr")).to_have_count(80)
        page.get_by_role("button", name="다음 쪽").click()
        expect(page.locator(".study-matrix tbody tr")).to_have_count(4)
        page.get_by_role("tab", name="보조 학습 · 시작 상태").click()
        expect(page.locator(".study-matrix")).to_contain_text("C02-CONFIRM")
        expect(
            page.locator(".study-matrix").get_by_role("cell", name="70", exact=True)
        ).to_have_count(79)
        page.get_by_role("tab", name="검증").click()
        page.get_by_label("동일 평가 조건").select_option("one")
        expect(page.locator(".study-matrix tbody tr")).to_have_count(3)
    for theme in ("dark", "light"):
        if theme == "light":
            page.get_by_role("button", name="밝은 테마").click()
        expect(page.locator("html")).to_have_attribute("data-theme", theme)
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), (
            width,
            theme,
            scenario,
        )
        page.evaluate(
            "Promise.allSettled(document.getAnimations().filter(a=>a instanceof CSSTransition).map(a=>a.finished))"
        )
        if folder:
            page.screenshot(path=folder / f"fixture-{width}-{scenario}-{theme}.png")
    page.close()
    assert not failures, failures
    return dict(width=width, scenario=scenario, themes=2, errors=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--screenshots", type=Path)
    parser.add_argument("--channel", choices=["chrome", "msedge"])
    settings = parser.parse_args()
    with sync_playwright() as p:
        b = p.chromium.launch(channel=settings.channel)
        for width in [1440, 390]:
            for case in ["populated", "empty", "error", "stale"]:
                print(json.dumps(run(b, settings.screenshots, width, case)))
        b.close()
