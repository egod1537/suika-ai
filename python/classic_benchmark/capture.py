"""Replay Classic input through the local browser and score complete native screenshots."""

import hashlib
from html import escape
from io import BytesIO
import json
import os
from pathlib import Path
import platform
import re
import shutil
import statistics
from types import SimpleNamespace
from typing import Callable, Literal
from urllib.parse import urlencode

from PIL import Image
from playwright.sync_api import Error as BrowserError, sync_playwright

from .pixels import compare


def frame_stem(name):
    if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+(?:/[a-zA-Z0-9_-]+)*", name):
        raise ValueError(f"Invalid frame name: {name!r}")
    return name.replace("/", "-")


def browser_binary():
    shell = shutil.which("chromium-headless-shell")
    if shell is None and os.name == "nt":
        base = Path(os.environ["LOCALAPPDATA"]) / "ms-playwright"
        shells = sorted(base.glob("chromium_headless_shell-*/**/*headless*shell*.exe"))
        if shells:
            shell = str(shells[-1])
    return shell


def read_capture(options, name):
    path = (options.references / (name + ".png")).resolve(strict=True)
    if not path.is_relative_to(options.references.resolve()):
        raise ValueError("Reference path outside capture directory")
    return path.read_bytes()


def checkpoint(page, options, run, name, turn, ticks, seconds, score, intro=None):
    # This setter affects decorative animation only. The command API does not
    # accept an object list, physics pose, or reference image.
    size = run["resolution"]
    state = page.evaluate("([t,c,i]) => { classic.time(t, c, i); return classic.state(); }",
                          [seconds, run["cloud_start"], intro])
    if page.locator("body").get_attribute("data-raster") != options.raster:
        raise RuntimeError(f"{name}: renderer changed during verification")
    width, height = size
    if page.locator("#board").bounding_box() != dict(x=0, y=0, width=width, height=height):
        raise AssertionError("Board is clipped or scaled")
    png = page.screenshot(type="png", scale="device")
    stem = frame_stem(name)
    actual_score = int(state["score"])
    row = dict(resolution=list(size), pixels=width * height)
    if options.references is not None:
        original = read_capture(options, name)
        with Image.open(BytesIO(original)) as reference, Image.open(BytesIO(png)) as actual:
            if reference.size != (width, height):
                raise ValueError(f"{name}: expected {size}, got {reference.size}")
            row.update(compare(reference, actual, include_playfield=True))
        (options.output / f"{stem}-reference.png").write_bytes(original)
        row["reference_sha256"] = hashlib.sha256(original).hexdigest()
    (options.output / f"{stem}-web.png").write_bytes(png)
    row.update(frame=name, turn=state["turn"], ticks=state["physics_ticks"], hud_seconds=seconds,
               score=actual_score, opening_seconds=intro, expected_score=score,
               expected_turn=turn, expected_ticks=ticks,
               state_ok=(state["turn"] == turn and state["physics_ticks"] == ticks
                         and (score is None or actual_score == score)),
               total_ticks=state["total_ticks"],
               raster=page.locator("body").get_attribute("data-raster"),
               player_x=float(page.locator("body").get_attribute("data-sim-aim")),
               current=state["current_token"], next=state["next_token"],
               actual_sha256=hashlib.sha256(png).hexdigest(),
               objects=state["objects"], engine=state["engine"], can_drop=state["can_drop"],
               termination_reason=state.get("termination_reason"))
    return row


def verify_replay(context, port, run, text, final):
    """Re-run every turn on a fresh C++ session, including the per-turn hashes."""
    api = f"http://127.0.0.1:{port}/api"
    data = {"seed": str(run.get("seed", 42))}
    if "tokens" in run:
        data["opening_sequence"] = run["tokens"]
    new = context.request.post(api + "/session", data=data)
    if not new.ok:
        raise RuntimeError(new.text())
    headers = {"X-Simulator-Session": new.json()["session"]}

    def command(**data):
        reply = context.request.post(api + "/command", data=data, headers=headers)
        if not reply.ok:
            raise RuntimeError(reply.text())
        return reply.json()

    state = command(command="load", text=text)
    if state["replay"]["total"] != len(run["drops"]):
        raise AssertionError("Replay length does not match the number of drops")
    for i in range(len(run["drops"])):
        state = command(command="step")
        progress = state["replay"]
        if progress["error"] or progress["index"] != i + 1:
            raise AssertionError(f"Replay diverged at drop {i + 1}: {progress['error']}")
    for field in ("score", "turn", "objects", "total_ticks"):
        if state[field] != final[field]:
            raise AssertionError(f"Replay ended with a different {field}")


def play(browser, options, run, case):
    size = run["resolution"]
    width, height = size
    context = browser.new_context(viewport={"width": width, "height": height}, device_scale_factor=1)
    page = context.new_page()
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    try:
        query = dict(manual=1, profile=options.profile, seed=run.get("seed", 42), raster=options.raster)
        if "tokens" in run:
            query["opening_sequence"] = ",".join(map(str, run["tokens"]))
        query = urlencode(query)
        response = page.goto(f"http://127.0.0.1:{options.port}/?{query}")
        if not response or not response.ok:
            raise RuntimeError("Local web server did not respond successfully")
        page.locator('body[data-sim-turn="0"]').wait_for(timeout=20000)
        if options.raster != page.locator("body").get_attribute("data-raster"):
            raise RuntimeError(f"Requested {options.raster} rendering is unavailable")
        if options.profile != page.locator("body").get_attribute("data-profile"):
            raise RuntimeError(f"Requested {options.profile} color profile is unavailable")
        if not page.evaluate("() => !!window.classic"):
            raise RuntimeError("Expected the Classic page with manual clock control")
        y = round(height * 793 / 1080)
        openings = run.get("openings", [])
        for name, seconds, intro in openings:
            yield checkpoint(page, options, run, name, 0, 0, seconds, 0, intro)
        if openings:
            page.evaluate("(t) => classic.time(t)", openings[-1][1])
        for name, x, seconds in run.get("aims", []):
            page.mouse.move(x, y)
            yield checkpoint(page, options, run, name, 0, 0, seconds, 0)
        for turn, drop in enumerate(run["drops"], 1):
            page.mouse.click(drop["x"], y)
            try:
                page.locator(f'body[data-sim-turn="{turn}"]').wait_for(timeout=5000)
            except BrowserError as error:
                state = page.evaluate("() => classic.state()")
                raise RuntimeError(f"Drop {turn} was not accepted (turn {state['turn']}, "
                                   f"score {state['score']}, {state.get('termination_reason') or 'in play'})") from error
            last = 0
            for name, ticks, seconds, score, *aim in drop["frames"]:
                # The recorded device rendered several fixed steps per
                # Update. Merge resolution and preview changes depend on it.
                for step in drop.get("updates", []):
                    if last < step <= ticks:
                        page.evaluate("(n) => classic.frame(n)", step - last)
                        last = step
                if ticks > last:
                    page.evaluate("(n) => classic.advance(n)", ticks - last)
                if aim:
                    page.mouse.move(aim[0], y)
                last = ticks
                pause = len(aim) == 2 and aim[1] == "pause"
                if pause:
                    page.keyboard.press("Escape")
                    page.locator('body[data-screen-state="paused"]').wait_for(timeout=3000)
                yield checkpoint(page, options, run, name, turn, ticks, seconds, score)
                if pause:
                    page.keyboard.press("Escape")
                    page.locator('body[data-screen-state="playing"]').wait_for(timeout=3000)
            if "until" in drop:
                page.evaluate("(n) => classic.advance(n)", drop["until"] - last)
        if errors:
            raise RuntimeError("\n".join(errors))
        final = page.evaluate("() => classic.state()")
        if "expected_termination" in run and final.get("termination_reason") != run["expected_termination"]:
            raise AssertionError(f"Expected termination {run['expected_termination']}, "
                                 f"got {final.get('termination_reason')}")
        if run["drops"]:
            replay = page.evaluate("() => classic.export()")
            (options.output / f"replay-{case}.jsonl").write_text(replay, encoding="utf-8")
            verify_replay(context, options.port, run, replay, final)
    finally:
        context.close()


def save_report(options, rows, duplicates, version, excluded_titles, errors, expected_frames):
    measured = [row for row in rows if "exact_percent" in row]
    good = sum(row["passes_99_exact"] for row in measured)
    resolutions = {}
    for w, h in sorted(set(tuple(row["resolution"]) for row in measured), reverse=True):
        values = [r["exact_percent"] for r in measured if r["resolution"] == [w, h]]
        resolutions[f"{w}x{h}"] = dict(frames=len(values), minimum=min(values),
                                        mean=statistics.mean(values), maximum=max(values))
    summary = {
        "schema_version": 1,
        "criteria": "Full native frame, all three RGB channels equal. No tolerance, crop or resizing.",
        "profile": options.profile,
        "raster": options.raster,
        "chromium": version,
        "platform": platform.system(),
        "resolutions": resolutions,
        "duplicates": duplicates,
        "excluded_title_menu": excluded_titles,
        "passed": good,
        "frames": len(rows),
        "expected_frames": expected_frames,
        "reference_frames": len(measured),
        "mean_exact_percent": statistics.mean(row["exact_percent"] for row in measured) if measured else None,
        "minimum_exact_percent": min((row["exact_percent"] for row in measured), default=None),
        "errors": errors,
        "ok": (not errors and good == len(measured) and len(rows) == expected_frames
               and all(row["state_ok"] for row in rows)),
        "results": rows,
    }
    output = options.output
    (output / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")
    if not measured:
        return summary
    links = []
    for row in measured:
        name = escape(row["frame"])
        label = f'{row["resolution"][1]}p · {name} · {row["score"]}점 · {row["exact_percent"]:.4f}%'
        links.append(f'<option value="{name.replace("/", "-")}" data-count="{row["exact_pixels"]}" '
                     f'data-total="{row["pixels"]}">{label}</option>')
    viewer = Path(__file__).with_name("capture.html").read_text(encoding="utf-8")
    html = viewer.replace("{{frames}}", "\n".join(links)).replace("{{result}}", f"{good} / {len(measured)}")
    details = [f'{size} · {r["frames"]}장 · 최저 {r["minimum"]:.4f}% · 평균 {r["mean"]:.4f}%'
               for size, r in resolutions.items()]
    device = "Windows 원본" if options.profile == "windows" else "격리 게스트 원본"
    renderer = "WebGL 2" if options.raster == "webgl" else "Canvas 2D"
    html = html.replace("{{summary}}", " &nbsp; / &nbsp; ".join([f"{device} · {renderer}", *details]))
    (output / "index.html").write_text(html, encoding="utf-8")
    return summary


def cases(spec):
    runs = spec["runs"]
    if not runs:
        raise ValueError("Suite has no cases")
    names, stems = set(), set()
    for index, run in enumerate(runs, 1):
        name = run.get("id", f"run-{index}")
        if frame_stem(name) != name or name in names:
            raise ValueError(f"Invalid or duplicate case ID: {name}")
        names.add(name)
        frames = [frame[0] for section in (run.get("openings", []), run.get("aims", []),
                                            *(drop["frames"] for drop in run["drops"])) for frame in section]
        if not frames:
            raise ValueError(f"Case {name} has no checkpoints")
        for frame in frames:
            stem = frame_stem(frame).lower()
            if stem in stems:
                raise ValueError(f"Duplicate frame filename: {frame}")
            stems.add(stem)
        yield name, run, frames


def capture_suite(scenes: str | Path, output: str | Path, *, references: str | Path | None = None,
                  port: int = 8781, profile: Literal["mesa", "windows"] = "mesa",
                  raster: Literal["canvas", "webgl"] = "canvas",
                  on_frame: Callable[[dict], None] | None = None) -> dict:
    """Replay a suite on a running local server and save screenshots, state and metrics."""
    if profile not in ("mesa", "windows") or raster not in ("canvas", "webgl"):
        raise ValueError("Invalid color profile or rasterizer")
    if not 1 <= port <= 65535:
        raise ValueError("Invalid server port")
    options = SimpleNamespace(scenes=Path(scenes), output=Path(output),
                              references=Path(references).resolve(strict=True) if references else None,
                              port=port, profile=profile, raster=raster)
    manifest = options.scenes.read_bytes()
    spec = json.loads(manifest)
    runs = list(cases(spec))
    expected = {frame for _, _, frames in runs for frame in frames}
    duplicates = spec.get("duplicates", [])
    titles = spec.get("excluded_title_menu", [])
    if (duplicates or titles) and options.references is None:
        raise ValueError("This suite requires original captures")
    if expected.intersection(titles):
        raise ValueError("Title menu frames cannot be counted as gameplay")
    for name, source in duplicates:
        frame_stem(name)
        if name in expected or source not in expected:
            raise ValueError("Each duplicate must refer to one frame included in the report")
        if read_capture(options, name) != read_capture(options, source):
            raise ValueError(f"{name} and {source} are no longer duplicates")
    if options.references is not None:
        digests = {hashlib.sha256(read_capture(options, name)).digest() for name in expected}
        if len(digests) != len(expected):
            raise ValueError("Exact duplicates must be listed separately")
    options.output.mkdir(parents=True, exist_ok=False)
    (options.output / "scenes.json").write_bytes(manifest)
    rows, errors = [], []
    version = None
    try:
        with sync_playwright() as pw:
            args = ["--mute-audio"]
            if options.raster == "webgl":
                args.append("--enable-gpu")
            browser = pw.chromium.launch(executable_path=browser_binary(), headless=True, args=args)
            try:
                version = browser.version
                for case, clip, _ in runs:
                    try:
                        for row in play(browser, options, clip, case):
                            row["case"] = case
                            rows.append(row)
                            if on_frame is not None:
                                on_frame(row.copy())
                    except (BrowserError, RuntimeError, AssertionError, ValueError, OSError) as error:
                        errors.append({"case": case, "message": str(error)})
            finally:
                browser.close()
    except BrowserError as error:
        errors.append({"case": None, "message": str(error)})
    return save_report(options, rows, duplicates, version, titles, errors, len(expected))
