"""Encode a sampled Classic timeline or the fixed 370th-action contrast."""

import argparse
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import ImageDraw

from perception.data.schemas import digest, write_json

from .film_style import (
    GOLD,
    INK,
    KINDS,
    LINE,
    MINT,
    RED,
    SIZE,
    SUB,
    bar,
    base,
    board,
    elapsed,
    paint,
    shell,
    tag,
    text,
)
from .replay_frames import load

FPS = 25
FULL = (64, 94, 518)
BOTH = ((54, 172, 451), (935, 172, 451))
TITLES = {
    "selected": ("선별 사례", "더블 수박 이후의 생존"),
    "search": ("탐색 실험", "세 수 앞을 보는 탐색"),
    "training": ("PPO 학습", "학습 중 기록한 최고점"),
    "grid": ("위치와 탐색 깊이", "768경기 중 최고점"),
    "student41": ("41칸 신경망", "탐색 없이 둔 한 판"),
    "teacher41": ("41칸 교사", "후보를 펼쳐 고른 한 판"),
    "survival41": ("41칸 실험", "수박 한 개 분량을 모은 뒤"),
}


def single_base(data):
    out = base()
    origin, title = TITLES[data["kind"]]
    d = ImageDraw.Draw(out)
    shell(out, data, FULL)
    tag(out, 64, 46, "CLASSIC   /   50 Hz")
    text(out, 526, 46, "위험선", 21, RED, 600, "r")
    for x in (536, 554, 572):
        d.line((x, 46, x + 9, 46), RED, 2)
    tag(out, 655, 46, origin + "   /   " + data["label"])
    text(out, 1370, 46, "4배속", 22, SUB, 650, "r")
    text(out, 653, 115, title, 49, INK, 750)
    if data["kind"] != "survival41":
        text(
            out,
            655,
            186,
            f"{data['actions']}칸   ·   입력 허용 후 {data['hold']}틱 대기   ·   실제 물리 기록",
            23,
            SUB,
            500,
        )
    for y in (229, 399, 526, 712):
        d.line((655, y, 1370, y), LINE, 2)
    for x, l in ((655, "점수"), (939, "투하"), (1170, "쌍 제거")):
        text(out, x, 276, l, 23, SUB, 550)
    for x, l in ((655, "투하한 과일"), (932, "다음 과일"), (1184, "위치 번호")):
        text(out, x, 440, l, 21, SUB, 550)
    text(out, 655, 577, "남은 재료량", 28, INK, 700)
    text(out, 655, 674, "체리 1개 기준", 19, SUB)
    text(out, 1012, 674, "수박 1,024", 19, SUB, 500, "m")
    text(out, 1370, 674, "더블 최소 2,048", 19, SUB, 500, "r")
    return out


def compose(data, row, template, last_event, removed):
    out = template.copy()
    if data["kind"] == "survival41":
        common = row["turn"] <= data["opening"]
        rule = (
            f"공통 2수 탐색  ·  {data['opening']}수까지"
            if common
            else f"{data['rule']} 탐색  ·  {data['opening'] + 1}수부터"
        )
        text(
            out,
            655,
            186,
            f"{rule}   ·   추가 대기 {data['hold']}틱",
            23,
            SUB if common else MINT,
            550,
        )
    board(out, data, row, FULL, MINT)
    text(out, 653, 342, f"{row['score']:,}", 66, MINT, 770)
    text(out, 937, 342, f"{row['turn']:,}", 61, INK, 730)
    text(out, 1168, 342, removed, 61, INK, 730)
    for x, k in ((655, row["token"]), (932, row["following"])):
        paint(out, (x + 22, 483), k, 21)
        text(out, x + 57, 483, KINDS[k], 26, INK, 650)
    text(out, 1184, 483, f"{row['action']} / {data['actions'] - 1}", 27, INK, 630)
    mass = sum(1 << k for k, _, __ in row["balls"])
    text(out, 1370, 576, f"{mass:,}", 36, MINT if mass >= 1024 else INK, 760, "r")
    bar(out, 655, 1370, 622, mass / 2048, height=12)
    ImageDraw.Draw(out).line((1012, 616, 1012, 640), INK, 3)
    if row["ended"]:
        line = "게임 종료"
        comment = f"최종 {row['score']:,}점   ·   {row['turn']}회 투하   ·   수박 쌍 제거 {removed}회"
        color = RED
    elif last_event:
        line = "수박 쌍 제거" if last_event["rank"] == 10 else "수박 생성"
        comment = f"{last_event['turn']}번째 투하   ·   {last_event['tick']:,}틱   ·   +{last_event['gain']}점"
        color = MINT
    else:
        line = "첫 수박까지"
        comment = "생성에 필요한 재료량은 체리 1,024개에 해당합니다."
        color = GOLD
    text(out, 654, 762, line, 33, color, 720)
    text(out, 655, 818, comment, 23, INK, 530)
    text(
        out,
        64,
        872,
        f"{elapsed(row['tick'])}  /  {elapsed(data['ticks'])}",
        19,
        SUB,
        600,
    )
    text(out, 582, 872, f"{row['tick']:,}틱", 19, SUB, 550, "r")
    bar(out, 655, 1370, 870, row["tick"] / data["ticks"])
    return out


def single(data):
    if data["stride"] * FPS != data["hz"] * 4:
        raise ValueError("incorrect playback speed")
    template = single_base(data)
    events = [e for e in data["events"] if e["rank"] >= 9]
    count = 0
    event = None
    for i, row in enumerate(data["frames"]):
        while events and events[0]["tick"] <= row["tick"]:
            event = events.pop(0)
            count += int(event["rank"] == 10)
        if i == 0:
            first = compose(data, row, template, event, count)
            yield first, FPS
        else:
            yield (
                compose(data, row, template, event, count),
                3 * FPS if row["ended"] else 1,
            )


def comparison_base(left, right):
    if (
        left["kind"] != "left"
        or right["kind"] != "right"
        or left["frames"][0]["balls"] != right["frames"][0]["balls"]
        or left["source_sha"] != right["source_sha"]
    ):
        raise ValueError("different origin")
    out = base()
    text(out, 54, 52, "한 칸 차이가 만든 두 결과", 38, INK, 760)
    text(out, 1386, 52, "선별 사례 225   /   64칸   /   50 Hz", 22, SUB, 590, "r")
    for data, box, accent in zip((left, right), BOTH, (RED, MINT), strict=True):
        shell(out, data, box)
        x = box[0]
        text(out, x, 118, f"첫 위치  {data['frames'][0]['action']}번", 29, accent, 730)
    text(out, 720, 176, "370번째 투하", 33, INK, 740, "m")
    text(out, 720, 228, "같은 판에서 시작", 23, SUB, 560, "m")
    text(out, 720, 270, "후속 수는 13번, 63번", 23, SUB, 560, "m")
    text(out, 720, 309, "추가 대기 28틱", 23, SUB, 560, "m")
    d = ImageDraw.Draw(out)
    for y in (365, 682):
        d.line((554, y, 886, y), LINE, 2)
    text(out, 720, 738, "실제 두 경로의 경과 시간", 19, SUB, 550, "m")
    text(out, 720, 856, "수박 2개가 만나면 둘 다 사라집니다.", 21, SUB, 550, "m")
    return out


def detail(tick):
    if tick <= 21678:
        return "3,754점", "첫 과일은 포도입니다.", "투하 위치만 한 칸 옮깁니다.", INK
    if tick < 21720:
        return "같은 포도", "왼쪽은 19번에,", "오른쪽은 20번에 놓습니다.", GOLD
    if tick < 21739:
        return "첫 수는 왼쪽 우세", "왼쪽 +16점", "오른쪽 +6점", GOLD
    if tick < 21768:
        return "오른쪽의 연쇄", "371번째 투하에서", "오른쪽이 110점을 얻습니다.", MINT
    if tick == 21768:
        return "멜론 생성", "파인애플 두 개가", "하나로 합쳐집니다.", MINT
    if tick == 21769:
        return "수박 두 개", "바로 다음 틱에", "두 번째 수박이 생깁니다.", MINT
    if tick <= 21775:
        return "수박 쌍 제거", "재료량 2,072 → 24", "아래 공간이 열립니다.", MINT
    return "372번째 투하", "왼쪽은 여기서 끝납니다.", "오른쪽은 608수까지 갑니다.", INK


def paired(left, right):
    template = comparison_base(left, right)
    for i, q in enumerate(right["frames"]):
        r = left["frames"][min(i, len(left["frames"]) - 1)]
        if not r["ended"] and r["tick"] != q["tick"]:
            raise ValueError("mismatched ticks")
        tick = q["tick"]
        out = template.copy()
        for data, row, box, accent in zip(
            (left, right), (r, q), BOTH, (RED, MINT), strict=True
        ):
            board(out, data, row, box, accent)
            x = box[0]
            text(out, x + box[2], 116, f"{row['score']:,}점", 37, INK, 750, "r")
            label = (
                "종료"
                if row["ended"]
                else f"{row['turn']}수   ·   위치 {row['action']}번"
            )
            text(out, x, 856, label, 23, accent, 700)
            text(out, x + box[2], 856, f"{row['tick']:,}틱", 21, SUB, 530, "r")
        title, a, b, color = detail(tick)
        text(out, 720, 435, title, 33, color, 760, "m")
        text(out, 720, 505, a, 23, INK, 550, "m")
        text(out, 720, 548, b, 23, INK, 550, "m")
        text(out, 720, 622, f"{tick:,}틱", 27, SUB, 620, "m")
        text(out, 720, 785, f"{i / 50:.2f}초", 33, INK, 760, "m")
        bar(out, 554, 886, 817, i / (len(right["frames"]) - 1))
        hold = {
            21678: 48,
            21720: 48,
            21750: 26,
            21768: 37,
            21769: 52,
            21770: 52,
            21805: 77,
        }.get(tick, 2)
        yield out, hold


def encode(output, frames):
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with TemporaryDirectory(dir=output.parent) as tmp:
        part = Path(tmp) / "replay.mp4"
        args = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{SIZE[0]}x{SIZE[1]}",
            "-r",
            str(FPS),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-filter_threads",
            "1",
            "-preset",
            "veryfast",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(part),
        ]
        with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
            try:
                for image, n in frames:
                    if image.mode != "RGB" or image.size != SIZE or n <= 0:
                        raise ValueError("bad video frame")
                    raw = image.tobytes()
                    for _ in range(n):
                        proc.stdin.write(raw)
                    count += n
            finally:
                proc.stdin.close()
            if proc.wait():
                raise RuntimeError("film encoding failed")
        specs = json.loads(
            subprocess.check_output(
                ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(part)]
            )
        )
        [stream] = specs["streams"]
        if (
            stream["codec_name"] != "h264"
            or int(stream["nb_frames"]) != count
            or (stream["width"], stream["height"]) != SIZE
            or stream["r_frame_rate"] != f"{FPS}/1"
        ):
            raise ValueError("different encoding")
        os.replace(part, output)
    return {
        "sha256": digest(output),
        "duration": count / FPS,
        "frames": count,
        "rate": FPS,
        "size": SIZE,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("input", type=Path, nargs="+")
    args = parser.parse_args()
    inputs = [load(p) for p in args.input]
    stream = single(inputs[0]) if len(inputs) == 1 else paired(*inputs)
    rec = encode(args.output, stream)
    rec["sources"] = [
        {k: v for k, v in d.items() if k not in ("frames", "events")} for d in inputs
    ]
    write_json(args.output.with_suffix(".receipt.json"), rec)
    print(args.output, rec["duration"], rec["frames"], rec["sha256"])
