"""Private, silent video of an evaluated web episode. No reconstructed renderer."""

import json
import shutil
import subprocess
from statistics import median

import numpy as np

from experiment_runtime.worker import read
from perception.adapters.web import H, W, browser
from perception.data.schemas import digest, write_json
from perception.inference.web_panel import result_screen

FPS = 25


def select_episode(source, variant):
    if variant not in ("high", "quick", "typical", "preview"):
        raise ValueError("full episodes only")
    episodes = source["episodes"]
    indices = [
        i
        for i, row in enumerate(episodes)
        if variant != "preview" or (row["terminal"] and not row["error"])
    ]
    rows = [episodes[i] for i in indices]
    if (
        source["format"] != "web-actions-v1"
        or not rows
        or any(
            r["error"]
            or not r["terminal"]
            or not r["commands"]
            or r["commands"][0]["tick"] != 0
            or len(r["commands"]) != r["length"]
            for r in rows
        )
    ):
        raise ValueError("need complete RGB-only episodes")
    if variant in ("high", "preview"):
        i = max(range(len(rows)), key=lambda j: rows[j]["score"])
    else:
        middle = median(r["score"] for r in rows)
        i = min(range(len(rows)), key=lambda j: abs(rows[j]["score"] - middle))
    return indices[i], rows[i]


def replay(c, view, row, speed):
    view.reset(row["seed"])
    env = view.env
    now = 0

    def advance(goal):
        nonlocal now
        while now < goal:
            n = min(goal - now, 2 * speed)
            view.present(n)
            now += n
            yield view.public_rgb()

    for i, cmd in enumerate(row["commands"]):
        if c.stopping():
            raise InterruptedError
        yield from advance(cmd["tick"])
        if now != env.frame_state()["total_ticks"] or not env.can_drop():
            raise ValueError("decision time drift")
        if i == 0:
            if env.frame_state()["objects"] or cmd["tick"] != 0 or env.score:
                raise ValueError("the first frame must show the untouched board")
            first = view.public_rgb()
            yield from [first] * FPS
        x = cmd["position"]
        if abs(env.action_position(cmd["action"]) - x) > 2e-6:
            raise ValueError("unknown drop position")
        view.aim(x)
        target = view.public_rgb()
        yield from [target] * (4 if speed == 1 else 2)
        view.drop()
        view.aim(3.104)
        if view.session.action != cmd["action"] or env.state_hash() != cmd["after"]:
            raise ValueError(f"replay drift at decision {i}")
        c.progress(
            "web_replay", i + 1, row["length"], "decisions", score=int(env.score)
        )
    yield from advance(row["game_ticks"])
    if (
        not env.is_finished()
        or env.state_hash() != row["final_hash"]
        or env.score != row["score"]
    ):
        raise ValueError("terminal replay mismatch")
    for _ in range(39):
        view.present(2)
        last = view.public_rgb()
        yield last
    if not result_screen(last):
        raise ValueError("no result panel")
    yield from [last] * (FPS * 3)


def record(c):
    variant = c.options["selection"]
    speed = c.options["speed"]
    if c.options.get("study_film"):
        from .study_film import validation_replay

        src, trace, idx, row = validation_replay(c)
    else:
        src = c.input("checkpoint")
        trace = read(src)
        idx, row = select_episode(trace, variant)
    tools = [shutil.which(t) for t in ("ffmpeg", "ffprobe")]
    if not all(tools):
        raise RuntimeError("ffmpeg and ffprobe required")
    target = c.path / "play.mp4"
    part = c.path / "play.tmp.mp4"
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
        f"{W}x{H}",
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
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(part),
    ]
    count = 0
    with browser() as view, subprocess.Popen(args, stdin=subprocess.PIPE) as enc:
        try:
            for im in replay(c, view, row, speed):
                if c.stopping():
                    raise InterruptedError
                enc.stdin.write(np.ascontiguousarray(im).data)
                count += 1
            enc.stdin.close()
            if enc.wait(timeout=30):
                raise RuntimeError("video encoding failed")
        finally:
            if enc.poll() is None:
                enc.kill()
    streams = json.loads(
        subprocess.check_output(
            [tools[1], "-v", "error", "-show_streams", "-of", "json", str(part)],
            timeout=15,
        )
    )["streams"]
    if len(streams) != 1:
        raise ValueError("expected a silent recording")
    v = streams[0]
    if (
        v["codec_name"] != "h264"
        or v["pix_fmt"] != "yuv420p"
        or int(v["nb_frames"]) != count
        or (v["width"], v["height"]) != (W, H)
        or part.stat().st_size > 450 * 1024**2
    ):
        raise ValueError("invalid video")
    part.replace(target)
    meta = dict(
        selection=variant,
        source_episodes=len(trace["episodes"]),
        completed_episodes=sum(
            bool(r["terminal"] and not r["error"]) for r in trace["episodes"]
        ),
        episode=idx,
        score=row["score"],
        source=trace["format"],
        verified_decisions=row.get("decisions", row["length"]),
        verified_drops=row["length"],
        first_decision=1,
        speed=speed,
        frames=count,
        fps=FPS,
        video_seconds=count / FPS,
        video_bytes=target.stat().st_size,
    )
    write_json(
        c.path / "recording.json",
        dict(
            **meta,
            sha256=digest(target),
            input_trace=digest(src),
            bundle=trace["bundle"],
            seed=row["seed"],
            final_hash=row["final_hash"],
            model_version=row.get("model_version"),
        ),
    )
    c.output("episode-video", target.name)
    c.output("recording", "recording.json")
    return meta
