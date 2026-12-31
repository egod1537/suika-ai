"""Exercise a real-time Classic round. No pose injection or manual simulation clock."""

import argparse
import json
from pathlib import Path
import random
import statistics

from playwright.sync_api import sync_playwright

from verify_classic import browser_binary


# Observe the poses supplied to the normal renderer, including interpolation.
# No fixed delay or synthetic requestAnimationFrame is used.
MONITOR = """
async () => {
  const {ClassicRenderer} = await import("/classic-render.js");
  const proto = ClassicRenderer.prototype, draw = proto.draw;
  const samples = [];
  let turn, active;
  window.samples = samples;
  proto.draw = function (view, ui) {
    const t = performance.now();
    draw.call(this, view, ui);
    const dt = performance.now() - t;
    if (turn !== view.turn) {
      turn = view.turn;
      active = view.objects.at(-1)?.id;
    }
    const fruit = view.objects.find(o => o.id === active);
    samples.push([t, dt, view.turn, view.objects.length, view.total_ticks,
                  !view.can_drop && !view.termination_reason ? fruit?.id : null, fruit?.y]);
  };
}
"""


def metrics(rows):
    times, costs, travel, moving = [], [], [], []
    started = False
    for a, b in zip(rows, rows[1:]):
        if a[2] != b[2] or a[5] is None or a[5] != b[5]:
            started = False
            continue
        times.append(b[0] - a[0])
        costs.append(b[1])
        travel.append(b[6] != a[6])
        # Count the initial presentation buffer in the overall numbers.
        # Separately measure repeats after the first observed displacement.
        if started:
            moving.append((times[-1], travel[-1]))
        started |= travel[-1]
    if not times:
        return None
    return {
        "samples": len(times),
        "fps": round(1000 / statistics.mean(times), 2),
        "mean_draw_ms": round(statistics.mean(costs), 2),
        "p95_draw_ms": round(sorted(costs)[int(.95 * len(costs))], 2),
        "p95_interval_ms": round(sorted(times)[int(.95 * len(times))], 2),
        "same_y_frames": travel.count(False),
        "distinct_y_percent": round(100 * sum(travel) / len(travel), 2),
        "moving_samples": len(moving),
        "moving_fps": round(1000 / statistics.mean(dt for dt, _ in moving), 2) if moving else None,
        "moving_same_y_frames": sum(not changed for _, changed in moving),
    }


def controls(browser, options):
    """Exercise live touch, sound, focus, menus, resize and software fallback."""
    page = browser.new_page(viewport={"width": 1280, "height": 720}, device_scale_factor=1, has_touch=True)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.add_init_script("""
        window.sounds = new Set();
        const play = HTMLAudioElement.prototype.play;
        HTMLAudioElement.prototype.play = function () {
          sounds.add(this);
          return play.call(this);
        };
    """)
    url = f"http://127.0.0.1:{options.port}/?seed=3&profile={options.profile}&raster={options.raster}"
    page.goto(url)
    page.locator('body[data-screen-state="ready"]').wait_for(timeout=20000)
    page.touchscreen.tap(640, 410)
    page.locator('body[data-screen-state="playing"][data-sim-turn="0"]').wait_for(timeout=3000)
    page.wait_for_function("() => [...sounds].some(s => !s.paused && s.currentTime > 0)", timeout=5000)
    page.touchscreen.tap(700, 410)
    page.locator('body[data-sim-turn="1"]').wait_for(timeout=3000)
    page.keyboard.press("KeyM")
    if not page.evaluate("() => [...sounds].every(s => s.paused)"):
        raise AssertionError("Mute did not stop the active sounds")
    page.keyboard.press("KeyM")
    page.locator('body[data-sim-ready="true"]').wait_for(timeout=6000)
    for k in ["Escape", "ArrowDown", "Enter"]:
        page.keyboard.press(k)
    if page.locator("#menu-heading").text_content() != "게임을 다시 시작하시겠습니까?":
        raise AssertionError("Retry should ask for confirmation inside the pause menu")
    page.keyboard.press("Enter")
    if (page.locator("body").get_attribute("data-sim-turn") != "1"
            or page.locator("#menu-heading").text_content() != "정지"):
        raise AssertionError("Cancelling retry did not preserve the current game")
    for k in ["ArrowDown", "Enter", "ArrowLeft", "Enter"]:
        page.keyboard.press(k)
    page.locator('body[data-screen-state="ready"][data-sim-turn="0"]').wait_for(timeout=5000)
    for k in ["Enter", "Escape", "ArrowUp", "Enter", "Escape", "ArrowUp", "Enter", "ArrowLeft", "Enter"]:
        page.keyboard.press(k)
    page.locator('body[data-screen-state="title"]').wait_for(timeout=4000)
    page.locator("#choices button").first.click()
    page.locator('body[data-screen-state="ready"]').wait_for(timeout=5000)
    page.set_viewport_size({"width": 1600, "height": 900})
    page.locator('body[data-screen-state="playing"]').wait_for(timeout=8000)
    if page.locator("body").get_attribute("data-raster") == "webgl":
        page.evaluate("""() => document.querySelector('#playfield').getContext('webgl2')
                         .getExtension('WEBGL_lose_context').loseContext()""")
        page.locator('body[data-raster="canvas"]').wait_for(timeout=5000)
    page.keyboard.press("Space")
    page.locator('body[data-sim-turn="1"]').wait_for(timeout=3000)
    page.close()
    if errors:
        raise AssertionError(errors)


def run(browser, options):
    w, h = options.width, options.width * 9 // 16
    page = browser.new_page(viewport={"width": w, "height": h}, device_scale_factor=1)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("response", lambda response: errors.append(f"{response.url} HTTP {response.status}")
            if response.status >= 400 else None)
    page.goto(f"http://127.0.0.1:{options.port}/?seed={options.seed}&mute&skip_intro"
              f"&raster={options.raster}&profile={options.profile}")
    page.locator('body[data-sim-ready="true"]').wait_for(timeout=15000)
    raster = page.locator("body").get_attribute("data-raster")
    if options.raster != "auto" and raster != options.raster:
        raise RuntimeError(f"Requested {options.raster}, got {raster}")
    page.evaluate(MONITOR)
    page.keyboard.press("Escape")
    page.locator('body[data-screen-state="paused"]').wait_for(timeout=5000)
    page.keyboard.press("Enter")
    page.locator('body[data-screen-state="playing"]').wait_for(timeout=5000)
    page.keyboard.down("ArrowRight")
    page.wait_for_timeout(160)
    page.keyboard.up("ArrowRight")
    if float(page.locator("body").get_attribute("data-sim-aim")) <= 3.104:
        raise AssertionError("Arrow key did not move the player")
    page.keyboard.press("KeyQ")
    page.locator('body[data-chart-page="2"]').wait_for(timeout=2000)
    page.keyboard.press("KeyE")
    page.locator('body[data-chart-page="0"]').wait_for(timeout=2000)
    rng = random.Random(options.seed)
    ended = False
    for turn in range(1, options.turns + 1):
        x = rng.randrange(64)
        page.mouse.click(round(w * (960 + (-2.66 + 5.16 * x / 63) * 108) / 1920), round(h * .72))
        page.locator(f'body[data-sim-turn="{turn}"]').wait_for(timeout=5000)
        page.locator('body[data-sim-ready="true"], body[data-screen-state="game_over"]').wait_for(timeout=6000)
        if page.locator("body").get_attribute("data-screen-state") == "game_over":
            ended = True
            break
        if turn == 1:
            page.keyboard.press("KeyV")
            page.wait_for_timeout(100)
            t = page.locator("body").get_attribute("data-render-tick")
            page.wait_for_timeout(150)
            if page.locator("body").get_attribute("data-render-tick") != t:
                raise AssertionError("Clock advanced while paused")
            page.keyboard.press("KeyV")
        if turn % 20 == 0:
            print(turn, page.locator("body").get_attribute("data-sim-score"), flush=True)
        page.wait_for_timeout(50)

    if ended:
        page.locator("#menu").wait_for(timeout=7000)
    score = int(page.locator("body").get_attribute("data-sim-score"))
    samples = page.evaluate("() => window.samples")
    result = {
        "size": [w, h], "profile": options.profile, "raster": raster, "seed": options.seed,
        "turns": turn, "score": score,
        "game_over": ended, "max_sprites": max(r[3] for r in samples),
        "first": metrics([r for r in samples if r[2] == 1]),
        "all": metrics(samples),
        "crowded": metrics([r for r in samples if r[3] >= 20]),
    }
    if options.output:
        options.output.mkdir(parents=True, exist_ok=False)
        page.screenshot(path=options.output / "end.png")
        (options.output / "frames.json").write_text(json.dumps(samples), encoding="utf-8")
    if ended:
        stored = page.evaluate("() => JSON.parse(localStorage['merge-sim.classic.scores'])")
        if [r["score"] for r in stored] != [score]:
            raise AssertionError("Finished score was not saved exactly once")
        page.keyboard.press("KeyE")
        page.locator('body[data-chart-page="1"]').wait_for(timeout=3000)
        page.mouse.click(round(w * .676), round(h * .6))
        page.locator('body[data-chart-page="0"]').wait_for(timeout=3000)
        page.locator("#choices button").nth(1).click()
        page.locator('body[data-chart-page="1"]').wait_for(timeout=3000)
        page.locator("#choices button").first.click()
    else:
        page.keyboard.press("KeyR")
    page.locator('body[data-sim-turn="0"][data-sim-score="0"][data-screen-state="playing"]').wait_for(timeout=5000)
    if errors:
        raise AssertionError(errors)
    page.close()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8781)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--turns", type=int, default=200)
    parser.add_argument("--raster", choices=("auto", "webgl", "canvas"), default="auto")
    parser.add_argument("--profile", choices=("mesa", "windows"), default="mesa")
    parser.add_argument("--controls", action="store_true", help="Check touch, menus, audio and context loss first")
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    if options.width < 320 or options.width % 16 or options.turns < 1:
        parser.error("Width must be divisible by 16 and at least 320. Use at least one turn.")
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=browser_binary(), headless=True,
                                     args=["--mute-audio", "--enable-gpu"])
        try:
            if options.controls:
                controls(browser, options)
            result = run(browser, options)
        finally:
            browser.close()
    data = json.dumps(result, indent=2)
    if options.output:
        (options.output / "metrics.json").write_text(data + "\n", encoding="utf-8")
    print(data)


if __name__ == "__main__":
    main()
