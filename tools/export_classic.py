"""Export the Classic board from an existing recovery. Never import or write into it."""

import argparse
import csv
import hashlib
import json
import math
import re
import struct
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "analysis/recovered-27277319"
OUTPUT = ROOT / "python/merge_sim/web_assets/classic"
FRUIT = ("cherry", "strawberry", "grape", "mandarin_orange", "persimmon", "apple",
         "pear", "peach", "pineapple", "melon", "watermelon")
SKIN = (
    "game_background", "game_fruits_box", "game_fruits_box_frontbar", "game_evolution_circle",
    "game_next_fruit_background", "game_current_score_background", "game_local_ranking_background",
    "menu_result_background", "menu_result_gameover_poppy", "menu_result_score_label_background",
    "menu_result_rankin_trophy", "title_background",
    "poppy_body", "poppy_eye_open", "poppy_eye_close", "poppy_eye_sadness", "poppy_mouth",
    "poppy_mouth_happy_large", "poppy_mouth_sad_large", "footer_background",
    "game_start_animation_go", "game_start_animation_ready", "game_start_animation_cloth_60",
    "game_start_animation_cloth_64", "game_start_animation_cloth_68",
    "game_start_animation_cloth_72", "game_start_animation_cloth_79",
)
SHARED = ("GoldBadge", "SilverBadge", "BronzeBadge", "PauseBackground", "MenuYellowButton",
          "MenuGrayButton", "keyboard_buttons", "MyScoreGoldBg", "MyScoreSilverBg", "MyScoreBg",
          "MyScoreBronzeBg", "NormalBadgeMyself", "LTriggerKeyboard", "RTriggerKeyboard",
          "PageIndicatorActiveYellow", "PageIndicatorActive", "PageIndicatorInactive",
          "LTriggerOutlineKeyboard", "RTriggerOutlineKeyboard", "DialogBackground",
          "LabeledDialogBackground", "menu_result_score_ranking_background")
SOUNDS = ("click", "drop", "game_over", "game_over_wow", "merge", "select", "watermelonMerge")
LABELS = ("0123456789- BEST SCORE오늘의 득점순위이번달전체내기록세계로컬일시정지계속하기"
          "다시시작게임오버종료소리켜기끄기재개도움말최고메뉴로돌아가기"
          "이동떨어뜨리차트업데이트변경신규저장점수합체임에도전타틀화면으가기!?:,./×"
          "플레이어인끝내기이전계속할까요아니오예최고기록축하합니다조회포기종료하시겠습니까취소네을"
          "월간종합획득순위권에 진입했습니다!\\축하합니다/총계별남았그만두")


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def font_metrics(asset, subset=None):
    # Preserve the original SDF and baseline. The browser computes coverage
    # from the alpha channel at the requested output scale.
    text = asset.read_text(encoding="utf-8-sig")
    glyphs, chars = text.split("m_GlyphTable:\n")[1].split("m_CharacterTable:\n")
    metrics = {}
    for glyph in glyphs.split("- m_Index: ")[1:]:
        index = int(glyph.splitlines()[0])
        rect = glyph.split("m_GlyphRect:\n")[1]
        def number(section, name):
            return float(re.search(r"m_" + name + r": ([-\d.]+)", section)[1])
        metrics[index] = [number(rect, k) for k in ("X", "Y", "Width", "Height")] + [
            number(glyph, k) for k in ("HorizontalBearingX", "HorizontalBearingY", "HorizontalAdvance",
                                       "Width", "Height")]
    return {
        "point": int(re.search(r"m_PointSize: (\d+)", text)[1]),
        "ascent": float(re.search(r"m_AscentLine: ([-\d.]+)", text)[1]),
        "descent": float(re.search(r"m_DescentLine: ([-\d.]+)", text)[1]),
        "padding": int(re.search(r"m_AtlasPadding: (\d+)", text)[1]),
        "glyphs": {chr(int(cp)): metrics[int(index)] for cp, index in re.findall(
            r"m_Unicode: (\d+)\s+m_GlyphIndex: (\d+)", chars)
            if subset is None or chr(int(cp)) in subset},
    }


def opening_clip(asset):
    """Read the unweighted Hermite curves of the two GameView opening clips."""
    text = asset.read_text(encoding="utf-8-sig")
    if set(re.findall(r"weightedMode: (\d+)", text)) != {"0"}:
        raise ValueError(f"Unexpected weighted curve in {asset}")
    tracks = {}
    for kind, body in re.findall(r"^  m_(Euler|Position|Scale|Float)Curves:\s*\n([\s\S]+?)(?=^  m_)", text, re.M):
        for curve in re.split(r"^  - (?:curve|serializedVersion):", body, flags=re.M)[1:]:
            name = re.search(r"^    path: (.*)$", curve, re.M)[1]
            if kind == "Float":
                key = re.search(r"^    attribute: (.*)$", curve, re.M)[1]
                if key not in ("m_IsActive", "m_Enabled", "m_Color.a"):
                    continue
                properties = [("a", key)]
            else:
                properties = {"Euler": [("z", "angle")], "Position": [("x", "x"), ("y", "y")],
                              "Scale": [("x", "scale")]}[kind]
            for axis, prop in properties:
                frames = []
                for t, value, before, after in re.findall(
                        r"time: (\S+)\s+value: (.+)\s+inSlope: (.+)\s+outSlope: (.+)", curve):
                    channel = []
                    for data in (value, before, after):
                        v = float(data if kind == "Float" else re.search(axis + r": ([^,}]+)", data)[1])
                        channel.append(v if math.isfinite(v) else None)
                    frames.append([float(t), *channel])
                if not frames:
                    raise ValueError(f"Missing curve {name}/{prop}")
                tracks.setdefault(name, {})[prop] = frames
    return {"length": float(re.search(r"m_StopTime: (\S+)", text)[1]), "tracks": tracks}


def opening_mesh(asset):
    """Use the sprite's tight triangles and pixel-space UV transform."""
    text = asset.read_text(encoding="utf-8-sig").split("m_RD:", 1)[1]
    vertices = bytes.fromhex(re.search(r"_typelessdata: (\w+)", text)[1])
    indices = bytes.fromhex(re.search(r"m_IndexBuffer: (\w+)", text)[1])
    count = int(re.search(r"m_VertexCount: (\d+)", text)[1])
    points = [struct.unpack_from("<ff", vertices, 12 * n) for n in range(count)]
    triangles = list(struct.unpack(f"<{len(indices) // 2}H", indices))
    if len(triangles) % 3 or max(triangles) >= count or "topology: 0" not in text:
        raise ValueError(f"Invalid sprite triangles in {asset}")
    u, cx, v, cy = map(float, re.search(
        r"uvTransform: \{x: ([^,]+), y: ([^,]+), z: ([^,]+), w: ([^}]+)\}", text).groups())
    if u != 100 or v != 100:
        raise ValueError(f"Unexpected pixels per unit in {asset}")
    return {"size": [int(2 * cx), int(2 * cy)], "vertices": points, "indices": triangles}


def export(source, output):
    source = source.resolve(strict=True)
    output = output.resolve()
    if output == source or source in output.parents:
        raise ValueError("Output must be outside the recovered project")
    output.mkdir(parents=True, exist_ok=True)
    assets = source / "Unity/ExportedProject/Assets"
    data = source / "Data"
    manifest = {"build": 27277319, "fruit": FRUIT, "fonts": {}, "files": {}}
    manifest["opening"] = [opening_clip(assets / "AnimationClip" / f"GameStartAnimation{part}.anim")
                           for part in ("Before", "After")]
    game = assets / "Skins/Classic/Textures/Game"
    manifest["meshes"] = {}
    for name in SKIN + tuple("game_start_animation_" + n for n in FRUIT):
        if name.startswith("game_start_animation_"):
            parent = game / "ko" if name.endswith(("_go", "_ready")) else game
            manifest["meshes"][name] = opening_mesh(parent / "GameStartAnimation" / (name + ".asset"))

    def copy(file, name, *, offset=0, size=None):
        target = output / name
        if not target.resolve().is_relative_to(output) or target.is_symlink():
            raise ValueError(f"Invalid export destination {target}")
        with file.open("rb") as f:
            f.seek(offset)
            raw = f.read(size)
        if size is not None and len(raw) != size:
            raise ValueError(f"Short read from {file}")
        if not target.exists() or target.read_bytes() != raw:
            target.write_bytes(raw)
        manifest["files"][name] = {
            "source": file.relative_to(source).as_posix(), "sha256": hashlib.sha256(raw).hexdigest()}
        if size is not None:
            manifest["files"][name].update(offset=offset, size=size)

    streams = {(r["file"], r["path_id"]): r for r in records(data / "streams.csv")}
    locations = {(r["file"], r["path_id"]): r["primary"]
                 for r in records(data / "Addressables/objects.csv") if r["type"] == "UnityEngine.Texture2D"}
    textures = list(records(data / "Texture2Ds.csv"))
    needed = list(SKIN) + list(FRUIT) + [n + "_sadness" for n in FRUIT]
    needed.extend("game_start_animation_" + n for n in FRUIT)
    for name in needed + list(SHARED):
        group = "defaultlocalgroup" if name in SHARED else "classicskin"
        choices = [r for r in textures if r["name"].strip() == name and group in r["png"]]
        if name == "title_background":
            choices = [r for r in choices if "/ko/Title/" in locations.get((r["file"], r["path_id"]), "")]
        if name.startswith("game_start_animation_"):
            choices = [r for r in choices if "/GameStartAnimation/" in locations.get((r["file"], r["path_id"]), "")
                       and (name not in ("game_start_animation_go", "game_start_animation_ready")
                            or "/ko/" in locations[r["file"], r["path_id"]])]
        if not choices or (len(choices) > 1 and name != "keyboard_buttons"):
            raise ValueError(f"Expected one texture for {name}, got {len(choices)}")
        # Use complete Texture2Ds. Sprite exports are tightly cropped and the
        # cherry's stem would otherwise shift the rotation pivot.
        copy(data / choices[0]["png"], name + ".png")
        row = choices[0]
        if row["format"] in ("10", "12"):
            # Hardware S3TC decoders round the palette differently from the
            # PNG extractor. Keep the actual blocks for native WebGL sampling.
            kind = "bc1" if row["format"] == "10" else "bc3"
            stream = streams[row["file"], row["path_id"]]
            blocks = ((int(row["width"]) + 3) // 4) * ((int(row["height"]) + 3) // 4)
            if int(stream["size"]) != blocks * (8 if kind == "bc1" else 16):
                raise ValueError(f"Unexpected {kind} size for {name}")
            copy(data / "Raw" / stream["member"], name + "." + kind,
                 offset=int(stream["offset"]), size=int(stream["size"]))
            manifest["files"][name + "." + kind].update(width=int(row["width"]), height=int(row["height"]))
    for name in ("CurrentScore", "HudTitleKo"):
        asset = next((assets / "Skins/Classic/Fonts/Game").rglob(name + ".asset"))
        manifest["fonts"][name] = font_metrics(asset)
        copy(asset.with_name(name + " Atlas.png"), name + ".png")
    manifest["fonts"]["ResultScore"] = font_metrics(assets / "MonoBehaviour/ResultScore.asset")
    copy(assets / "Texture2D/ResultScore Atlas.png", "ResultScore.png")
    for name in ("RocknrollJa", "RocknrollKo", "RocknrollOutlineKo"):
        asset = assets / "Fonts" / (name + ".asset")
        manifest["fonts"][name] = font_metrics(asset, LABELS)
        copy(asset.with_name(name + " Atlas.png"), name + ".png")
    for name in ("MenuButtonNonSelectedKo", "MenuButtonYellowKo"):
        asset = assets / "Fonts/FontAssets" / (name + ".asset")
        manifest["fonts"][name] = font_metrics(asset, LABELS)
        copy(asset.with_name(name + " Atlas.png"), name + ".png")
    for name in SOUNDS:
        copy(assets / "Skins/Classic/Sounds/SE" / (name + ".ogg"), name + ".ogg")
    copy(next((assets / "Skins/Classic/Sounds").rglob("bgm.ogg")), "bgm.ogg")
    manifest_path = output / "sprites.json"
    if manifest_path.is_symlink():
        raise ValueError("Refusing to follow a symlink for the export manifest")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {len(manifest['files'])} Classic assets to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    export(args.source, args.output)
