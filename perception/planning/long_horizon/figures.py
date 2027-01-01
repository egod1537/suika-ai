"""Produce self-contained scientific figures from audit tables. No network or fonts required."""

import argparse
import csv
from collections import defaultdict
from html import escape
from math import ceil, floor
from pathlib import Path

import numpy as np

from .curves import read
from .public_records import export
from .statistics import paired

INK = "#132c3d"
MUTED = "#476073"
LINE = "#d6e1e6"
MINT = "#07796f"
RUST = "#b04325"
BLUE = "#2664b7"
YELLOW = "#f5c45d"
PALE = "#eef4f6"
GRAY = "#97aaba"


class Chart:
    def __init__(self, width, height, title, subtitle, description):
        self.width = width
        self.data = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title detail" xml:lang="ko">',
            f'<title id="title">{escape(title)}</title><desc id="detail">{escape(description)}</desc>',
            '<style>text{font-family:"Apple SD Gothic Neo","Malgun Gothic","Noto Sans CJK KR",sans-serif;font-variant-numeric:tabular-nums}</style>',
        ]
        self.rect(0, 0, width, height, "#ffffff")
        self.rect(34, 28, 5, 50, MINT)
        self.text(52, 47, title, 23, bold=True)
        self.text(52, 76, subtitle, 15, fill=MUTED)
        self.line(34, 96, width - 34, 96, LINE)

    def rect(self, x, y, w, h, color, extra=""):
        self.data.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{color}" {extra}/>'
        )

    def circle(self, x, y, r, color, extra=""):
        self.data.append(
            f'<circle cx="{x:.3f}" cy="{y:.3f}" r="{r:.3f}" fill="{color}" {extra}/>'
        )

    def text(self, x, y, label, size=15, *, fill=INK, anchor="start", bold=False):
        weight = "700" if bold else "400"
        self.data.append(
            f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" fill="{fill}" font-size="{size}" font-weight="{weight}">{escape(str(label))}</text>'
        )

    def line(self, x, y, a, b, stroke=LINE, w=1, extra=""):
        self.data.append(
            f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{a:.2f}" y2="{b:.2f}" stroke="{stroke}" stroke-width="{w}" {extra}/>'
        )

    def path(self, points, stroke, width=2, fill="none", extra=""):
        d = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        self.data.append(
            f'<polyline points="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{width}" {extra}/>'
        )

    def finish(self):
        return "\n".join([*self.data, "</svg>"]) + "\n"


def read_fixed(folder, which):
    meta = read(folder / f"{which}-runs.json")
    ids = {j["job"]: j for j in meta["models"]}
    results = defaultdict(dict)
    with (folder / f"{which}-fixed.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            k = (row["job_id"], int(row["epoch"]))
            i = int(row["env_index"])
            if i in results[k] or k[0] not in ids:
                raise ValueError("unregistered or repeated fixed game")
            results[k][i] = int(row["score"])
    n = len(meta["fixed_seeds"])
    # Keep the exact order of paired_games, including Monte Carlo resampling.
    order = np.argsort(meta["fixed_seeds"])
    if len(set(meta["fixed_seeds"])) != n:
        raise ValueError("duplicate validation seed")
    output = defaultdict(list)
    with (folder / f"{which}-checkpoints.csv").open(encoding="utf8") as f:
        for r in csv.DictReader(f):
            k = r["job_id"], int(r["epoch"])
            sample = results.pop(k)
            scores = np.array([sample[j] for j in order])
            if (
                len(sample) != n
                or not np.isclose(scores.mean(), float(r["mean"]))
                or not np.isclose(np.median(scores), float(r["median"]))
            ):
                raise ValueError("different validation outcomes")
            output[k[0]].append(dict(**r, scores=scores))
    if (
        results
        or set(output) != set(ids)
        or any(
            len(q) != ids[i]["audit"]["validations"]
            or int(q[-1]["epoch"]) != ids[i]["audit"]["latest"]
            for i, q in output.items()
        )
    ):
        raise ValueError("incomplete fixed series")
    return ids, output


def pilot_effects(folder):
    ids, samples = read_fixed(folder, "pilot")
    models = {
        v["config"].removeprefix("nm-").removesuffix("-pilot"): i
        for i, v in ids.items()
    }
    pairs = [
        (f"spatial-b{i}", "spatial-b1", name)
        for i, name in enumerate(
            ("모서리", "동종 짝", "연쇄 경로", "공간·끼임", "위험선 여유", "여섯 성분"),
            2,
        )
    ]
    pairs.append(("spatial-b8", "spatial-b8control", "추가 특징"))
    for suffix, scale in (("005", "0.05"), ("050", "0.50"), ("100", "1.00")):
        pairs.append((f"spatial-b4-s{suffix}", "spatial-b1", "연쇄 경로  λ = " + scale))
    for name, control in (("actor", "가치망 초기화"), ("full", "가치망 유지")):
        pairs.append(("lh-b-" + name, "lh-a-" + name, control))
    measurements = []
    for arm, control, caption in pairs:
        test, ref = models[arm], models[control]
        if (
            ids[test]["seed"] != ids[ref]["seed"]
            or ids[test]["actor_parameters"] != ids[ref]["actor_parameters"]
        ):
            raise ValueError("unmatched training seed or model size")
        a, b = samples[ref][-1], samples[test][-1]
        result = paired(a["scores"], b["scores"])
        measurements.append(
            dict(
                arm=arm,
                caption=caption,
                control=control,
                seed=ids[test]["seed"],
                reference=float(a["mean"]),
                mean=float(b["mean"]),
                p10=float(b["p10"]),
                **result,
            )
        )
    return measurements


def intervals(rows):
    w = 1160
    h = 724
    g = Chart(
        w,
        h,
        "공간 전략 파일럿 · 검증 점수 차이",
        "훈련 시드 1개씩  /  100,352회 결정  /  공통 검증 20판  /  가로선은 환경 시드를 짝지어 재표집한 95% 구간",
        "단일 훈련 시드의 효과를 점으로 표시했다. 시드 사이의 학습 변동은 이 구간에 포함되지 않는다.",
    )
    left, right = 343, 845
    a = min(-100, 100 * floor(min(q["ci"][0] for q in rows) / 100))
    b = max(100, 100 * ceil(max(q["ci"][1] for q in rows) / 100))

    def scale(x):
        return left + (x - a) / (b - a) * (right - left)

    labels = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B4", "B4", "B4", "B", "B"]
    for x, t, align in [
        (40, "모델", "start"),
        (106, "변경한 항목", "start"),
        (303, "대조군", "end"),
        (947, "평균", "end"),
        (1031, "P10", "end"),
        (1116, "평균 차이", "end"),
    ]:
        g.text(x, 126, t, 14, anchor=align, fill=MUTED, bold=True)
    for t in range(a, b + 1, 100):
        g.text(scale(t), 126, f"{t:+d}" if t else "0", 13, anchor="middle", fill=MUTED)
        g.line(
            scale(t), 140, scale(t), 631, INK if not t else LINE, 1.5 if not t else 1
        )
    for i, row in enumerate(rows):
        y = 159 + 40 * i + (10 if i >= 7 else 0) + (10 if i >= 10 else 0)
        if i in (7, 10):
            g.line(34, y - 25, 1126, y - 25, GRAY)
        a0, b0 = row["ci"]
        d = row["delta"]
        col = MINT if d > 0 else RUST
        g.text(40, y + 5, labels[i], 16, bold=True)
        g.text(106, y + 5, row["caption"], 15)
        g.text(
            303,
            y + 5,
            ("동일 용량" if i == 6 else "B1" if i < 10 else "A"),
            14,
            anchor="end",
            fill=MUTED,
        )
        g.line(scale(a0), y, scale(b0), y, col, 2)
        for value in (a0, b0):
            g.line(scale(value), y - 4, scale(value), y + 4, col, 1.8)
        g.circle(scale(d), y, 5, col)
        for x, key in [(947, "mean"), (1031, "p10")]:
            g.text(x, y + 5, f"{row[key]:,.1f}", 15, anchor="end")
        g.text(1116, y + 5, f"{d:+.1f}", 15, bold=True, fill=col, anchor="end")
    g.line(34, 650, 1126, 650, LINE)
    g.text(
        40,
        677,
        "B2~B7의 기본 보정 강도는 0.2이며 B8은 같은 입력 폭을 갖는 대조 모델과 비교했다.",
        14,
        fill=MUTED,
    )
    g.text(
        40,
        701,
        "마지막 두 줄은 같은 41번 부모에서 시작한 B군과 A군의 비교다. 학습 시드 간 변동은 반영되지 않았다.",
        14,
        fill=MUTED,
    )
    return g.finish()


def floor_diagram(data):
    charts = [
        (1054, 324, "기본 연구"),
        (126040, 286, "모서리 가중치 비교"),
        (225, 297, "선별한 성공 기록"),
    ]
    index = {(r["seed"], r["turn"]): r for r in data["rows"]}
    geometry = data["geometry"]
    radii = geometry["radii"]
    scale = 52
    width = geometry["width"] * scale
    threshold = data["danger_line"]
    g = Chart(
        1180,
        786,
        "수박과 멜론의 바닥 배치 · 실제 위치와 가정한 위치",
        "세 장면 모두 같은 물리 축척  /  W 수박   M 멜론  /  점선은 큰 두 과일을 반대쪽 벽과 서로에 닿게 옮겼을 때의 경계",
        "작은 과일이 수박이나 멜론 바로 아래 있어도 가상 배치와 겹치지 않을 수 있다. 반대로 바깥에 있어도 가상 배치와 겹칠 수 있다.",
    )
    for j, (s, t, group) in enumerate(charts):
        q = index[s, t]
        base = 612
        l = 44 + 386 * j

        def xy(x, y):
            return l + x * scale, base - y * scale

        g.text(l, 128, group, 14, fill=MUTED)
        g.text(l, 157, f"시드 {s}  ·  {t}수 뒤", 19, bold=True)
        g.text(l + width, 157, f"{q['score']:,}점", 15, fill=MUTED, anchor="end")
        bound = base - scale * threshold
        g.rect(l, bound, width, base - bound, "#f6f9fa")
        g.path(
            [(l, bound), (l, base), (l + width, base), (l + width, bound)], GRAY, 1.5
        )
        g.line(l, bound, l + width, bound, RUST, 1.25, 'stroke-dasharray="4 4"')
        g.text(l + width, bound - 7, "위험선", 12, fill=RUST, anchor="end")
        for k, key in ((10, "w"), (9, "m")):
            x, y = xy(q[key + "x"], q[key + "y"])
            g.circle(
                x,
                y,
                scale * radii[k],
                "#bce2d9" if k == 10 else "#d1e4fc",
                f'stroke="{MINT if k == 10 else BLUE}" stroke-width="2" fill-opacity="0.8"',
            )
        for ball in q["small"]:
            x, y = xy(ball["x"], ball["y"])
            hits = ball["gap"] < 0
            color = (
                RUST
                if hits and ball["below"]
                else YELLOW
                if hits
                else MINT
                if ball["below"]
                else "#c4d1da"
            )
            g.circle(
                x, y, scale * ball["r"], color, 'stroke="white" stroke-width="1.4"'
            )
            if ball["below"]:
                g.circle(x, y, 2.8, "#ffffff")
            elif hits:
                for sign in (-1, 1):
                    g.line(x - 4, y - 4 * sign, x + 4, y + 4 * sign, INK, 1.8)
        for x, y, r in q["ideal"]:
            for color, weight in (("#ffffff", 4), (INK, 1.8)):
                g.circle(
                    *xy(x, y),
                    r * scale,
                    "none",
                    f'stroke="{color}" stroke-width="{weight}" stroke-dasharray="7 5"',
                )
        for k in ("w", "m"):
            x, y = xy(q[k + "x"], q[k + "y"])
            g.text(x, y + 7, k.upper(), 22, bold=True, anchor="middle")
        n = q["below"]
        outside = q["outside_intruders"]
        g.text(
            l,
            642,
            f"아래 {n}개 중 {q['nonintruding']}개는 겹치지 않음"
            if n
            else "두 과일 아래에 작은 과일 없음",
            16,
            bold=True,
        )
        g.text(
            l,
            669,
            f"바깥에서 겹침 {outside}개   ·   높이 차 {q['top_excess']:+.3f}",
            15,
            fill=MUTED,
        )
    g.line(34, 692, 1146, 692, LINE)
    for x, c, t in (
        (49, MINT, "아래 · 안 겹침"),
        (264, RUST, "아래 · 겹침"),
        (445, YELLOW, "바깥 · 겹침"),
        (628, "#c4d1da", "그 밖의 과일"),
    ):
        g.circle(x, 722, 8, c)
        if c in (MINT, RUST):
            g.circle(x, 722, 2.5, "#ffffff")
        if c == YELLOW:
            for sign in (-1, 1):
                g.line(x - 3, 722 - 3 * sign, x + 3, 722 + 3 * sign, INK, 1.7)
        g.text(x + 16, 727, t, 15)
    g.line(842, 722, 887, 722, INK, 2, 'stroke-dasharray="7 5"')
    g.text(898, 727, "가정한 수박·멜론의 경계", 15)
    g.text(
        40,
        762,
        "높이 차는 실제 두 과일의 상단에서 가정한 상단을 뺀 값이다. 합체 직후에는 일시적으로 원이 겹치면서 음수가 될 수 있다.",
        14,
        fill=MUTED,
    )
    return g.finish()


def robustness_map(data):
    samples = {(r["offset"], r["delay"]): r for r in data["local"]}
    offsets = list(range(-8, 9))
    delays = sorted({q for _, q in samples})
    if (
        len(samples) != len(data["local"])
        or len(samples) != 476
        or delays != [0, 8, *range(16, 41), 55]
        or set(samples) != {(i, t) for i in offsets for t in delays}
    ):
        raise ValueError("incomplete local grid")
    total = sum(q["success"] for q in samples.values())
    if total != data["cycles"]:
        raise ValueError("different selected outcome count")
    g = Chart(
        1148,
        800,
        "370번째 수의 위치와 추가 대기 시간 · 시드 225",
        "동일한 369수 뒤 포도 위치와 대기만 변경  /  371·372수는 13번과 63번으로 고정  /  선별한 성공 기록에서만 측정",
        f"476개 위치·시간 조합 중 {total}개가 372수에 수박 쌍을 제거했다. 좁은 위치 범위와 대기 시간이 함께 영향을 준다.",
    )
    sx, sy = 37, 20
    x0, y0 = 105, 163

    def x(i):
        return x0 + (i + 8) * sx

    def y(t):
        return y0 + delays.index(t) * sy

    g.text(x0, 122, "20번 위치에서 옮긴 거리  ·  1단위 = 64칸 간격의 ⅛", 15, bold=True)
    g.text(x0 - 22, 148, "틱", 14, fill=MUTED, anchor="end")
    for i in offsets:
        g.text(
            x(i) + sx / 2,
            148,
            str(i) if i <= 0 else f"+{i}",
            14,
            anchor="middle",
            bold=i == 0,
            fill=INK if i == 0 else MUTED,
        )
    for t in delays:
        g.text(
            x0 - 22,
            y(t) + 15,
            t,
            14,
            anchor="end",
            bold=t in (17, 28),
            fill=INK if t in (17, 28) else MUTED,
        )
        for i in offsets:
            ok = samples[i, t]["success"]
            g.rect(x(i) + 0.8, y(t) + 0.7, sx - 1.6, sy - 1.4, MINT if ok else PALE)
            if ok:
                g.circle(x(i) + sx / 2, y(t) + sy / 2, 2.3, "#ffffff")
    for t in (16, 55):
        g.line(x0 - 13, y(t), x0 + 17 * sx, y(t), GRAY, 1.5, 'stroke-dasharray="4 3"')
    for key, tag, c in (((-5, 17), "A", INK), ((0, 28), "B", RUST)):
        i, t = key
        g.rect(
            x(i) - sx,
            y(t) - sy,
            3 * sx,
            3 * sy,
            "none",
            f'stroke="{c}" stroke-width="2.8"',
        )
        g.circle(
            x(i) + sx / 2,
            y(t) + sy / 2,
            10,
            "#ffffff",
            f'stroke="{c}" stroke-width="1.8"',
        )
        g.text(
            x(i) + sx / 2,
            y(t) + sy / 2 + 5,
            tag,
            14,
            anchor="middle",
            fill=c,
            bold=True,
        )
    g.line(766, 117, 766, 722, LINE)
    l = 799
    g.text(l, 152, "372수에 더블 수박", 18, bold=True)
    g.text(l, 201, f"{total} / {len(samples)}", 36, fill=MINT, bold=True)
    g.rect(l, 226, 22, 15, MINT)
    g.circle(l + 11, 233.5, 2.3, "#ffffff")
    g.text(l + 33, 239, "제거", 15)
    g.rect(l + 114, 226, 22, 15, PALE)
    g.text(l + 147, 239, "미제거", 15)
    for row, (i, t, tag, c, label) in enumerate(
        (
            (-5, 17, "A", INK, "주변 9곳이 모두 성공"),
            (0, 28, "B", RUST, "원래 기록의 위치와 대기"),
        )
    ):
        u = 302 + row * 171
        q = samples[i, t]
        n = sum(
            samples[a, b]["success"]
            for a in range(i - 1, i + 2)
            for b in range(t - 1, t + 2)
        )
        g.line(l, u - 26, 1106, u - 26, LINE)
        g.text(l, u, tag + "    " + label, 17, fill=c, bold=True)
        g.text(l, u + 34, f"x = {q['x']:.5f}   /   +{t}틱", 16, fill=MUTED)
        g.text(l, u + 87, f"{n} / 9", 31, fill=c, bold=True)
        g.text(l + 124, u + 86, "인접 3 × 3 성공", 15, fill=MUTED)
    g.line(l, 620, 1106, 620, LINE)
    g.text(l, 655, "이웃은 좌우 한 단위와", 15)
    g.text(l, 680, "대기 ±1틱을 함께 바꾼 아홉 칸이다.", 15)
    g.line(34, 744, 1114, 744, LINE)
    g.text(
        40,
        775,
        "행은 실험한 대기 시간만 같은 간격으로 놓았다. 0·8·55틱 주변은 연속 측정이 아니다. 다른 게임의 성공률은 이 표로 추정할 수 없다.",
        14,
        fill=MUTED,
    )
    return g.finish()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("series", choices=("pilot", "study"))
    ap.add_argument("--folder", type=Path, default=Path("../docs/research/v01"))
    args = ap.parse_args()
    folder = args.folder
    if args.series == "pilot":
        rows = pilot_effects(folder)
        export(folder / "pilot-effects.json", rows)
        export(folder / "pilot.svg", intervals(rows))
    elif args.series == "study":
        export(folder / "floor.svg", floor_diagram(read(folder / "floor.json")))
        export(
            folder / "robustness.svg", robustness_map(read(folder / "robustness.json"))
        )


if __name__ == "__main__":
    main()
