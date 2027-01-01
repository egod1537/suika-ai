"""Verify an independent paused camera. No live browser or external page is used."""

import argparse
import base64
import io
import os
import time
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw

from perception.adapters.simulator import SimulatorAdapter
from perception.data.provider_simulator import rollout, simulator
from perception.data.schemas import write_json


def overlay(snap, profile, category):
    image = Image.fromarray(snap.rgb).crop(profile.rect(profile.board))
    w, h = image.size
    ink = ImageDraw.Draw(image)
    for o in snap.objects:
        x, y = o.x * w / profile.width, h - o.y * h / profile.height
        r = o.radius * w / profile.width
        ink.ellipse((x - r, y - r, x + r, y + r), outline="#ffffff", width=2)
        ink.line((x - 6, y, x + 6, y), fill="black", width=3)
        ink.line((x, y - 6, x, y + 6), fill="black", width=3)
        dx, dy = o.vx * w / profile.width * 0.08, -o.vy * h / profile.height * 0.08
        if dx * dx + dy * dy > 4:
            ink.line((x, y, x + dx, y + dy), fill="#3f1622", width=5)
            ink.line((x, y, x + dx, y + dy), fill="white", width=2)
            ink.ellipse((x + dx - 4, y + dy - 4, x + dx + 4, y + dy + 4), fill="white")
    ink.text(
        (10, 8),
        f"{category}   tick {snap.tick}   n={len(snap.objects)}",
        fill="white",
        font_size=23,
    )
    return image


def roundtrip(page, rgb, tick):
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG", compress_level=1)
    data = base64.b64encode(buf.getvalue()).decode("ascii")
    stamp = page.evaluate(
        """async ([encoded,tick]) => {
        const image = new Image();
        image.src = 'data:image/png;base64,' + encoded;
        await image.decode();
        const c=document.querySelector('canvas');
        c.getContext('2d').drawImage(image,0,0);
        c.dataset.tick=String(tick);
        return [Number(c.dataset.tick),innerWidth,innerHeight,devicePixelRatio];
    }""",
        [data, tick],
    )
    if stamp != [tick, rgb.shape[1], rgb.shape[0], 1]:
        raise RuntimeError("browser clock/viewport mismatch")
    pixels = np.array(
        Image.open(io.BytesIO(page.screenshot(type="png"))).convert("RGB")
    )
    if page.evaluate("Number(document.querySelector('canvas').dataset.tick)") != tick:
        raise RuntimeError("browser advanced during screenshot")
    return np.count_nonzero(np.any(rgb != pixels, axis=2))


def check(cfg, out, page, pygame):
    env, p = simulator(cfg)
    out.mkdir(exist_ok=True, parents=True)
    categories = {}
    elapsed = {k: [] for k in ("camera", "browser", "pygame")}

    def timed(name, fn):
        t = time.perf_counter()
        v = fn()
        elapsed[name].append(time.perf_counter() - t)
        return v

    sheet = Image.new("RGB", (6 * 216, 5 * 312))
    diff = 0
    for seed in range(9452, 9457):
        plan = rollout(env, p, seed, "random", 155)
        probe = {
            0: "empty",
            min(8, plan.boundaries[0] - 1): "falling",
            plan.merges[len(plan.merges) // 2] - 1: "before",
            plan.merges[len(plan.merges) // 2]: "after",
            plan.boundaries[-3]: "dense",
            plan.boundaries[-1]: "terminal" if plan.terminal else "late",
        }
        env.reset(seed)
        adapter = SimulatorAdapter(env, p, episode_id=f"audit{seed}", seed=seed)

        def inspect(t, probe=probe, adapter=adapter):
            nonlocal diff
            category = probe[t]
            h = env.state_hash()
            snap = timed("camera", adapter.capture)
            again = adapter.capture()
            if (
                snap.tick != t
                or snap.metadata() != again.metadata()
                or not np.array_equal(snap.rgb, again.rgb)
            ):
                raise RuntimeError("recapture mismatch")
            if page:
                diff += int(timed("browser", lambda: roundtrip(page, snap.rgb, t)))
            if pygame:
                timed(
                    "pygame",
                    lambda: env.render_rgb(width=p.viewport[0], height=p.viewport[1]),
                )
            if env.state_hash() != h:
                raise RuntimeError("observation changed simulator")
            n = len(categories)
            path = f"{n:02}_{category}.png"
            vis = overlay(snap, p, category)
            vis.save(out / path)
            if n in (0, 4):
                Image.fromarray(snap.rgb).save(out / f"rgb-{n}.png")
            sheet.paste(vis.resize((216, 312)), ((n % 6) * 216, (n // 6) * 312))
            categories[path] = dict(
                tick=t,
                objects=len(snap.objects),
                wall=any(
                    min(o.x - o.radius, p.width - o.x - o.radius) < 0.05
                    for o in snap.objects
                ),
                terminal=bool(snap.ui["gameplay_state"] == "game_over"),
            )

        inspect(0)
        tick = 0
        for a, boundary in zip(plan.actions, plan.boundaries, strict=True):
            if any(tick < t <= boundary for t in probe):
                env.begin_decision(a)
                while env.decision_active():
                    env.tick()
                    tick += 1
                    if tick in probe:
                        inspect(tick)
            else:
                env.step(a)
                tick = boundary
        if env.state_hash() != plan.final_hash:
            raise RuntimeError("replay mismatch")
    if len(categories) < 20 or not any(s["wall"] for s in categories.values()) or diff:
        raise RuntimeError(
            f"incomplete or divergent audit: {len(categories)} overlays, {diff} wrong pixels"
        )
    sheet.save(out / "contact.png")
    stats = dict(
        profile=p.profile_id,
        overlays=len(categories),
        mismatched_pixels=diff if page else None,
        wall_samples=sum(s["wall"] for s in categories.values()),
        checked_replays=5,
    )
    for key, times in elapsed.items():
        if times:
            stats[key + "_fps"] = len(times) / sum(times)
            stats[key + "_p95_ms"] = float(np.percentile(times, 95) * 1000)
    if page:
        stats["browser_including_camera_fps"] = len(elapsed["camera"]) / (
            sum(elapsed["camera"]) + sum(elapsed["browser"])
        )
    write_json(out / "audit.json", dict(summary=stats, samples=categories))
    print(stats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dataset_actual.yaml")
    ap.add_argument("--out", default="runtime/audit")
    ap.add_argument("--browser", action="store_true")
    ap.add_argument("--pygame", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if not args.browser:
        return check(cfg, Path(args.out), None, args.pygame)
    from playwright.sync_api import sync_playwright

    w, h = cfg["layout"]["viewport"]
    with sync_playwright() as manager:
        browser = manager.chromium.launch(
            executable_path=os.environ.get("CHROMIUM_PATH")
        )
        try:
            page = browser.new_page(
                viewport={"width": w, "height": h}, device_scale_factor=1
            )
            page.set_content(
                f'<body style="margin:0"><canvas style="display:block" width="{w}" height="{h}"></canvas></body>'
            )
            check(cfg, Path(args.out), page, args.pygame)
        finally:
            browser.close()


if __name__ == "__main__":
    main()
