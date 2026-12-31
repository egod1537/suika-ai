"""Offline recording of one real RGB actor episode, verifying every decision hash."""

import json
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from perception.adapters.display import CANVAS, INK, MUTED, PALETTE
from perception.data.schemas import write_json

SIZE = (1280, 800)
FPS = 30
SPEED = 3
ACCENT = (110, 239, 197)
WARN = (255, 139, 145)
LINE = (45, 64, 86)
LEFT, TOP, W, H = 64, 50, 504, 700
X, RIGHT = 632, 1220


@lru_cache(maxsize=64)
def face(size, style="regular"):
    if style == "mono":
        name, i = "SFNSMono.ttf", 0
    elif style == "number":
        name, i = "Avenir Next.ttc", 0
    else:
        name, i = "AppleSDGothicNeo.ttc", 6 if style == "bold" else 2
    return ImageFont.truetype(str(Path("/System/Library/Fonts") / name), size, index=i)


def label(d, x, y, txt, size=22, color=INK, style="regular", anchor="lm"):
    d.text((x, y), str(txt), fill=color, font=face(size, style), anchor=anchor)


def clock(t):
    return f"{int(t) // 60:02}:{int(t) % 60:02}"


def backdrop(row):
    image = Image.new("RGB", SIZE, CANVAS)
    d = ImageDraw.Draw(image)
    d.rounded_rectangle(
        (LEFT - 10, TOP - 10, LEFT + W + 9, TOP + H + 9), radius=11, fill=LINE
    )
    d.rounded_rectangle((X, 46, X + 122, 80), radius=17, fill=ACCENT)
    label(d, X + 61, 64, "RGB ONLY", 18, CANVAS, "number", "mm")
    label(d, X + 145, 64, "MERGE LAB   /   PPO", 20, MUTED, "mono")
    label(d, RIGHT, 64, f"×{SPEED}  재생", 20, MUTED, "bold", "rm")
    label(d, X, 133, "신경망 플레이", 43, INK, "bold")
    for y in [183, 389, 584]:
        d.line((X, y, RIGHT, y), fill=LINE, width=2)
    label(d, X, 224, "점수", 23, MUTED, "bold")
    label(d, X + 307, 224, "투하 횟수", 23, MUTED, "bold")
    label(d, X, 430, "선택한 위치", 22, MUTED, "bold")
    label(d, X, 625, "행동 확률", 20, MUTED)
    label(d, X + 206, 625, "화면 → 행동", 20, MUTED)
    label(d, X + 446, 625, "MCTS 호출", 20, MUTED)
    label(d, X + 446, 668, "0", 28, INK, "number")
    label(d, X, 742, "독립 물리 환경    /    RGB 4프레임 + CNN + PPO", 19, MUTED)
    return image


def decision_panel(base, row, i, token, following, position, action):
    image = base.copy()
    d = ImageDraw.Draw(image)
    label(d, RIGHT, 132, f"{i + 1:02} / {row['length']:02}", 23, MUTED, "mono", "rm")
    label(d, X + 304, 286, i + 1, 72, INK, "number")
    for x, k, text in [(X, token, "이번 투하"), (X + 305, following, "다음")]:
        label(d, x, 352, text, 20, MUTED)
        d.ellipse((x + 111, 335, x + 145, 369), fill=PALETTE[k])
    label(d, RIGHT, 430, f"{action + 1} / 64", 22, ACCENT, "mono", "rm")
    gap = 9.25
    for j in range(64):
        x = X + int(gap * j)
        active = j == action
        d.rounded_rectangle(
            (x, 462 if active else 473, x + 5, 513 if active else 502),
            2,
            fill=ACCENT if active else LINE,
        )
    label(d, X, 544, "왼쪽", 18, MUTED)
    label(
        d, (X + RIGHT) // 2, 544, f"가로 {position * 100:.1f}%", 20, INK, "bold", "mm"
    )
    label(d, RIGHT, 544, "오른쪽", 18, MUTED, "regular", "rm")
    label(d, X, 668, f"{row['confidence'][i]:.1%}", 28, INK, "number")
    label(d, X + 206, 668, f"{row['latency'][i]:.1f} ms", 28, INK, "number")
    return image


def compose(panel, display, state, p, position, elapsed, progress, finished):
    # Re-render the independent instrument view at the actual physics tick.
    source = Image.fromarray(display.render(state, visibility=False)[0])
    l, t = display.origin
    w, h = display.size
    board = source.resize((W, H), Image.Resampling.LANCZOS, box=(l, t, l + w, t + h))
    image = panel.copy()
    image.paste(board, (LEFT, TOP))
    d = ImageDraw.Draw(image)
    danger = TOP + round(H * (1 - state["danger_line"] / p.height))
    for x in range(LEFT, LEFT + W - 6, 17):
        d.line((x, danger, x + 6, danger), fill=(177, 101, 122), width=2)
    px = LEFT + round(position * W)
    d.polygon([(px - 8, TOP - 20), (px + 8, TOP - 20), (px, TOP - 8)], fill=ACCENT)
    label(d, X - 3, 286, state["score"], 72, ACCENT, "number")
    label(d, RIGHT, 743, clock(elapsed), 20, INK, "mono", "rm")
    d.rectangle((LEFT, 776, RIGHT, 780), fill=LINE)
    d.rectangle((LEFT, 776, LEFT + int((RIGHT - LEFT) * progress), 780), fill=ACCENT)
    if finished:
        d.rectangle((X, 90, RIGHT, 172), fill=CANVAS)
        label(d, X, 133, "게임 종료", 43, WARN, "bold")
        label(d, RIGHT, 132, "최종 결과", 23, MUTED, "bold", "rm")
    return image


def tick_stride(hz, fps=FPS, speed=SPEED):
    stride, remainder = divmod(hz * speed, fps)
    if stride < 1 or remainder:
        raise ValueError("nonintegral recording cadence")
    return stride


def frames(c, scene, row):
    env, p, display = scene
    env.reset(row["seed"])
    if p.actions != 64:
        raise ValueError("recording profile")
    stride = tick_stride(p.hz)
    base = backdrop(row)
    tick = 0
    total = row["game_ticks"]
    if not 0 < total <= p.hz * 60 * 12:
        raise ValueError("recording duration")
    for i, (action, expected) in enumerate(
        zip(row["actions"], row["decision_hashes"], strict=True)
    ):
        if c.stopping():
            raise InterruptedError
        s = env.frame_state()
        pos = env.action_position(action) / p.width
        panel = decision_panel(
            base, row, i, s["current_token"], s["next_token"], pos, action
        )
        if not i:
            intro = compose(panel, display, s, p, pos, 0, 0, False)
            yield from [intro] * FPS
        env.begin_decision(action)
        while env.decision_active():
            env.tick()
            tick += 1
            if tick % stride == 0:
                yield compose(
                    panel,
                    display,
                    env.frame_state(),
                    p,
                    pos,
                    tick / p.hz,
                    tick / total,
                    False,
                )
        if env.state_hash() != expected:
            raise ValueError("recording diverged from RGB actor")
        c.progress("recording", i + 1, row["length"], "decisions", score=env.score)
    if not env.is_terminated() or env.score != row["score"] or tick != total:
        raise ValueError("invalid recording endpoint")
    ending = compose(panel, display, env.frame_state(), p, pos, tick / p.hz, 1, True)
    yield from [ending] * (FPS * 3)


def record(c, scene, row):
    if row["error"] or row["illegal"] or row["truncated"] or not row["terminal"]:
        raise ValueError("a complete episode is required")
    tools = [shutil.which(p) for p in ("ffmpeg", "ffprobe")]
    if not all(tools):
        raise RuntimeError("recording requires ffmpeg and ffprobe on the Mac")
    target = c.path / "play.mp4"
    partial = target.with_suffix(".tmp.mp4")
    args = [
        tools[0],
        "-nostdin",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1280x800",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-filter_threads",
        "1",
        "-threads",
        "2",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(partial),
    ]
    count = 0
    with subprocess.Popen(args, stdin=subprocess.PIPE) as enc:
        try:
            for frame in frames(c, scene, row):
                enc.stdin.write(frame.tobytes())
                count += 1
            enc.stdin.close()
            if enc.wait(timeout=30):
                raise RuntimeError("encoding failed")
        finally:
            if enc.poll() is None:
                enc.kill()
    stream = json.loads(
        subprocess.check_output(
            [tools[1], "-v", "error", "-show_streams", "-of", "json", str(partial)],
            timeout=15,
        )
    )["streams"]
    if (
        len(stream) != 1
        or stream[0]["codec_name"] != "h264"
        or int(stream[0]["nb_frames"]) != count
        or (stream[0]["width"], stream[0]["height"]) != SIZE
        or partial.stat().st_size > 192 * 1024**2
    ):
        raise ValueError("invalid encoded stream")
    partial.replace(target)
    c.output("episode-video", target.name)
    meta = dict(
        frames=count,
        fps=FPS,
        speed=SPEED,
        verified_decisions=row["length"],
        video_seconds=count / FPS,
    )
    write_json(
        c.path / "recording.json",
        dict(
            **meta,
            seed=row["seed"],
            score=row["score"],
            physics_ticks=row["game_ticks"],
            config_hash=scene[1].config_hash,
            policy_bundle=c.req.checkpoint_id,
        ),
    )
    c.output("recording", "recording.json")
    return meta
