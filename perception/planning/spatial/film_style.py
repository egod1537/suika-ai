"""Original instrument graphics for the native replay journal. No game artwork."""

from functools import lru_cache
from math import floor
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SIZE = (1440, 900)
BG = "#101a26"
BOARD = "#1c293a"
INK = "#f0f5f9"
SUB = "#a4b4ca"
LINE = "#33445b"
FINE = "#27364a"
MINT = "#64e4bc"
RED = "#ff988a"
GOLD = "#ffd276"
DARK = "#152235"
KINDS = (
    "체리",
    "딸기",
    "포도",
    "한라봉",
    "감",
    "사과",
    "배",
    "복숭아",
    "파인애플",
    "멜론",
    "수박",
)
COLORS = (
    "#ff7976",
    "#ff9abd",
    "#c4abff",
    "#ffb45c",
    "#ff8f60",
    "#ec6a77",
    "#f5daa4",
    "#ffb8b0",
    "#f3d366",
    "#a7d774",
    "#53d9ac",
)


@lru_cache(maxsize=64)
def font(size, weight):
    for name in (
        "C:/Windows/Fonts/NotoSansKR-VF.ttf",
        "/System/Library/Fonts/AppleSDGothicNeo.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "C:/Windows/Fonts/malgunbd.ttf",
    ):
        if Path(name).is_file():
            index = (
                (6 if weight >= 650 else 3)
                if "AppleSD" in name
                else 1
                if "CJK" in name
                else 0
            )
            face = ImageFont.truetype(name, size, index=index)
            if "VF.ttf" in name:
                face.set_variation_by_axes([weight])
            return face
    raise RuntimeError("Missing Korean system font")


@lru_cache(maxsize=4096)
def glyph(txt, size, color, weight):
    f = font(size, weight)
    x0, y0, x1, y1 = f.getbbox(txt, anchor="lm")
    image = Image.new("RGBA", (x1 - x0 + 4, y1 - y0 + 4))
    ImageDraw.Draw(image).text((2 - x0, 2 - y0), txt, fill=color, font=f, anchor="lm")
    return image, y0 - 2


def text(image, x, y, txt, size=24, color=INK, weight=550, align="l"):
    tile, dy = glyph(str(txt), size, color, weight)
    left = int(x - {"l": 0, "m": 0.5, "r": 1}[align] * tile.width)
    top = int(y + dy)
    if (
        left < -2
        or left + tile.width > image.width + 2
        or top < 0
        or top + tile.height > image.height
    ):
        raise ValueError(f"label outside frame: {txt}")
    image.paste(tile, (left, top), tile)


@lru_cache(maxsize=100)
def disk(k, r):
    scale = 3
    sz = scale * (2 * r)
    tile = Image.new("RGBA", (sz, sz))
    d = ImageDraw.Draw(tile)
    d.ellipse((0, 0, sz - 1, sz - 1), fill=COLORS[k], outline=BG, width=4)
    if k >= 8:
        d.ellipse((13, 13, sz - 14, sz - 14), outline=DARK, width=3)
    tile = tile.resize((2 * r, 2 * r), Image.Resampling.LANCZOS)
    title = KINDS[k] if k >= 6 else str(k + 1)
    size = min(32, round(r * 0.52)) if k >= 6 else min(23, r)
    g, dy = glyph(title, size, DARK, 780)
    tile.alpha_composite(g, (int(r - g.width / 2), r + dy))
    return tile


def paint(image, xy, k, r):
    q = disk(k, r)
    image.paste(q, (round(xy[0]) - r, round(xy[1]) - r), q)


def shell(image, data, box):
    left, top, w = box
    scale = w / data["width"]
    bottom = top + round(scale * data["height"])
    right = left + w
    d = ImageDraw.Draw(image)
    d.rectangle((left, top, right, bottom), fill=BOARD)
    for k in range(1, 8):
        y = bottom - round(k * scale)
        d.line((left, y, right, y), FINE, 1)
    for k in range(1, 6):
        x = left + round(w * k / 6)
        d.line((x, top, x, bottom), FINE, 1)
    d.line(
        [
            (left - 1, top),
            (left - 1, bottom + 2),
            (right + 1, bottom + 2),
            (right + 1, top),
        ],
        LINE,
        4,
    )
    y = bottom - round(data["danger"] * scale)
    for x in range(left + 1, right, 18):
        d.line((x, y, min(x + 8, right), y), RED, 2)


def board(image, data, row, box, accent):
    left, top, w = box
    scale = w / data["width"]
    bottom = top + round(scale * data["height"])
    d = ImageDraw.Draw(image)
    x = round(left + scale * row["x"])
    d.polygon([(x - 9, top - 13), (x + 9, top - 13), (x, top - 3)], fill=accent)
    for k, u, v in row["balls"]:
        r = round(data["radii"][k] * scale)
        paint(image, (left + scale * u, bottom - scale * v), k, r)


def bar(image, start, end, y, fraction, color=MINT, height=6):
    d = ImageDraw.Draw(image)
    d.rectangle((start, y, end, y + height - 1), LINE)
    x = floor((end - start) * min(1, max(0, fraction)))
    if x:
        d.rectangle((start, y, start + x - 1, y + height - 1), color)


def base():
    return Image.new("RGB", SIZE, BG)


def tag(image, x, y, txt, color=MINT):
    text(image, x, y, txt, 21, color, 700)


def elapsed(tick):
    seconds = tick // 50
    return f"{seconds // 60:02d}:{seconds % 60:02d}"
