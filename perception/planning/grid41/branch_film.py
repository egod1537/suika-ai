"""Reproduce the first Mac training loss and the alternate pair saved by its teacher."""

import argparse
from pathlib import Path

from PIL import ImageDraw

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest, write_json
from planning.long_horizon.public_records import export
from planning.spatial.film_style import (
    GOLD,
    INK,
    LINE,
    MINT,
    RED,
    SUB,
    bar,
    base,
    board,
    paint,
    shell,
    text,
)
from planning.spatial.replay_film import BOTH, encode
from planning.spatial.replay_frames import interval, sample
from planning.spatial.selected import desktop

from .collect import path_for, replay, unpack
from .design import DATA, HOLD, PROFILE, PUBLIC, allocation, identity, read, world
from .release_fit import rows

CASE = PUBLIC / "grid41-branch.json"
ROOT = (11629, 1886, "9fc7b644c5eb35c7")
# Time, real score, state after the engine's full decision interval.
BRANCHES = (
    ((30, 11638, 1950, "f85597a7122f1b6a"),),
    ((31, 11663, 1951, "6f034d37f79dbfea"), (18, 11712, 1982, "d8a944aa667ca55c")),
)


def origin():
    csv = PUBLIC / "grid41-rescue.csv"
    if read(csv.with_suffix(".json"))["rows_sha256"] != digest(csv):
        raise ValueError("different audit")
    r = rows(csv)[0]
    if [
        int(r[k]) for k in ("index", "action", "witness_a", "witness_b", "anticipated")
    ] != [0, 30, 31, 18, 1]:
        raise ValueError("different witness")
    return int(r["seed"])


def release(exe):
    seed = origin()
    src = path_for(DATA, "train", 0, 4)
    g = unpack(src, identity(exe))
    replay(g, seed, 4)
    t = g["turns"][-1]
    choices = [q[:2] for q in t["deep"]]
    if (
        len(g["turns"]) != 200
        or t["before"] != ROOT[2]
        or t["a"] != 30
        or t["predicted_end"]
        or [31, 18] not in choices
        or g["final"] != BRANCHES[0][0][-1]
    ):
        raise ValueError("teacher record mismatch")
    record = {
        "seed": seed,
        "source": digest(src),
        "prefix": [q["a"] for q in g["turns"][:-1]],
        "hold": HOLD,
        "root": list(ROOT),
        "beam_replies": choices,
        "paths": BRANCHES,
    }
    export(CASE, {"record": record, "sha256": digest_obj(record)})


def validate(doc, seed):
    r = doc["record"]
    if (
        digest_obj(r) != doc["sha256"]
        or r["seed"] != seed
        or seed != allocation()["train"][0]
        or r["root"] != list(ROOT)
        or len(r["prefix"]) != 199
        or r["hold"] != HOLD
        or any(type(k) is not int or k not in range(41) for k in r["prefix"])
        or [31, 18] not in r["beam_replies"]
        or digest_obj(r["paths"]) != digest_obj(BRANCHES)
    ):
        raise ValueError("wrong 200th decision")
    return r


def footage(r, side):
    sim, p = world()
    sim.reset(r["seed"])
    for k in r["prefix"]:
        desktop(sim, p, k, HOLD)
    initial = sim.frame_state()
    if (initial["total_ticks"], sim.score, sim.state_hash()) != ROOT or (
        initial["current_token"],
        initial["next_token"],
        p.hz,
        p.actions,
    ) != (0, 2, 50, 41):
        raise ValueError("use the matching Mac build")
    frames = []
    for i, (a, tick, score, h) in enumerate(BRANCHES[side]):
        s = sim.frame_state()
        args = (sim, p, PROFILE, 200 + i, a, s["current_token"], s["next_token"])
        if not frames:
            frames.append(sample(*args))
        for _ in interval(sim, a, HOLD):
            frames.append(sample(*args))
        if (
            sim.state_hash() != h
            or sim.score != score
            or frames[-1]["tick"] != tick
            or sim.is_finished() != (side == 0)
            or sim.is_truncated()
        ):
            raise ValueError("different real continuation")
    if [f["tick"] for f in frames] != list(range(ROOT[0], tick + 1)):
        raise ValueError("missing physics tick")
    return {
        "width": p.width,
        "height": p.height,
        "danger": initial["danger_line"],
        "radii": p.radii,
    }, frames


def caption(i):
    if i < 3:
        return (
            "같은 출발점",
            "체리를 한 칸 옆에 놓으면",
            "결과가 어떻게 바뀔까요?",
            INK,
            0,
        )
    if i < 6:
        return (
            "두 곳 모두 +64점",
            "배 두 개와 복숭아 두 개가",
            "차례로 합쳐집니다.",
            GOLD,
            7,
        )
    if i < 9:
        return ("오른쪽 +1점", "31번에 놓은 체리는", "딸기로 합쳐집니다.", MINT, 1)
    if i < 35:
        return ("왼쪽은 종료", "30번을 안전하다고 본", "예측이 빗나갔습니다.", RED, 0)
    if i < 61:
        return ("오른쪽은 다음 수", "이미 검토했던 18번에", "포도를 놓습니다.", MINT, 2)
    if i < 83:
        return ("포도부터 3연쇄", "6점, 10점, 15점을 더해", "31점을 얻습니다.", MINT, 5)
    return (
        "두 수 뒤 생존",
        "31번과 18번을 선택하면",
        "한 번 더 둘 수 있습니다.",
        MINT,
        2,
    )


def film(doc):
    r = validate(doc, origin())
    info, left = footage(r, 0)
    same, right = footage(r, 1)
    if info != same or left[0]["balls"] != right[0]["balls"]:
        raise ValueError("different starting scene")
    plate = base()
    text(plate, 54, 50, "체리를 한 칸 옮겨 살린 두 수", 39, INK, 750)
    text(plate, 1386, 50, "41칸   /   훈련 사례 1   /   50 Hz", 22, SUB, 590, "r")
    for box, name, color in zip(
        BOTH, ("교사의 선택   30번", "다른 후보   31번"), (RED, MINT), strict=True
    ):
        shell(plate, info, box)
        text(plate, box[0], 118, name, 28, color, 720)
    text(plate, 720, 223, "시작 점수  1,886점", 23, SUB, 540, "m")
    text(plate, 720, 263, "추가 대기  28틱", 22, SUB, 540, "m")
    draw = ImageDraw.Draw(plate)
    for y in (307, 678):
        draw.line((554, y, 886, y), LINE, 2)
    text(plate, 720, 726, "분기 후 실제 경과 시간", 20, SUB, 540, "m")
    text(plate, 720, 856, "주요 순간을 천천히 재생합니다.", 19, SUB, 540, "m")
    for i, b in enumerate(right):
        out = plate.copy()
        text(out, 720, 166, f"{b['turn']}번째 투하", 33, INK, 735, "m")
        a = left[min(i, len(left) - 1)]
        for q, box, accent in zip((a, b), BOTH, (RED, MINT), strict=True):
            board(out, info, q, box, accent)
            x = box[0]
            text(out, x + box[2], 116, f"{q['score']:,}점", 37, INK, 750, "r")
            label = (
                "게임 종료"
                if q["ended"]
                else f"{q['turn']}수   ·   위치 {q['action']}번"
            )
            text(out, x, 856, label, 23, accent, 700)
            text(out, x + box[2], 856, f"{q['tick']:,}틱", 21, SUB, 530, "r")
        title, line1, line2, color, k = caption(i)
        paint(out, (720, 385), k, 35)
        text(out, 720, 477, title, 35, color, 740, "m")
        text(out, 720, 556, line1, 23, INK, 550, "m")
        text(out, 720, 601, line2, 23, INK, 550, "m")
        text(out, 720, 779, f"{i / 50:.2f}초", 34, INK, 710, "m")
        bar(out, 554, 886, 817, i / (len(right) - 1))
        yield out, {0: 62, 3: 47, 6: 56, 9: 41, 35: 40, 61: 36, 83: 78}.get(i, 2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--release", type=Path)
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.release:
        release(args.release)
    result = encode(args.output, film(read(CASE)))
    result["case"] = digest(CASE)
    write_json(args.output.with_suffix(".receipt.json"), result)
    print(result)
