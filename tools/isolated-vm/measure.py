"""Measure a full frame against an existing local web session at native size."""

import argparse
from io import BytesIO
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright


def compare(reference, actual):
    if reference.size != actual.size:
        raise ValueError(f"Resolution mismatch: {reference.size} vs {actual.size}")
    rgb = [np.asarray(frame.convert("RGB"), dtype=np.int16) for frame in (reference, actual)]
    if any(np.ptp(frame) == 0 or np.all(frame == frame[0, 0]) for frame in rgb):
        raise ValueError("Refusing to compare a blank frame")
    error = np.abs(rgb[0] - rgb[1])
    worst = error.max(axis=2)
    exact = int(np.count_nonzero(worst == 0))
    return {
        "resolution": list(reference.size),
        "pixels": int(worst.size),
        "exact_pixels": exact,
        "exact_percent": 100 * exact / worst.size,
        "within_3_percent": 100 * np.count_nonzero(worst <= 3) / worst.size,
        "within_10_percent": 100 * np.count_nonzero(worst <= 10) / worst.size,
        "mae": float(error.mean()),
        "passes_99_exact": 100 * exact >= 99 * worst.size,
    }


def capture(size, tokens, aim):
    width, height = size
    if not (0 <= aim[0] < width and 0 <= aim[1] < height):
        raise ValueError("Pointer outside the viewport")
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=shutil.which("chromium-headless-shell"))
        page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=1)
        response = page.goto("http://127.0.0.1:8778/?opening_sequence=" + ",".join(map(str, tokens)),
                             wait_until="networkidle")
        if not response or not response.ok:
            raise RuntimeError("Local web server did not respond successfully")
        page.locator('body[data-sim-turn="0"]').wait_for()
        state = page.locator("body").evaluate("node => ({...node.dataset})")
        if (int(state["simCurrent"]), int(state["simNext"])) != tuple(tokens):
            raise RuntimeError("Unexpected preview tokens")
        if page.locator("#board").bounding_box() != dict(x=0, y=0, width=width, height=height):
            raise RuntimeError("The board does not fill the viewport")
        page.mouse.move(*aim)
        page.evaluate("() => document.fonts.ready.then(() => new Promise(r => "
                      "requestAnimationFrame(() => requestAnimationFrame(() => r(true)))))")
        png = page.screenshot(type="png")
        browser.close()
        return png


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokens", type=int, nargs=2, required=True)
    parser.add_argument("--aim", type=int, nargs=2, required=True)
    parser.add_argument("--reference-name", help="Original filename before the read-only bind mount")
    options = parser.parse_args()
    with Image.open(options.reference) as reference:
        png = capture(reference.size, options.tokens, options.aim)
        with Image.open(BytesIO(png)) as actual:
            report = compare(reference, actual)
    report.update(reference=options.reference_name or options.reference.name,
                  tokens=options.tokens, aim=options.aim,
                  scope="pre-drop, visible state only; no seed or timing equivalence verified")
    options.output.mkdir(parents=True, exist_ok=False)
    (options.output / "web.png").write_bytes(png)
    data = json.dumps(report, indent=2, allow_nan=False)
    (options.output / "metrics.json").write_text(data + "\n", encoding="utf-8")
    print(data)


if __name__ == "__main__":
    main()
