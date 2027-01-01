"""Paired fixed-panel estimates and cost axes, solely from released numeric records."""

import argparse
from collections import defaultdict
from math import ceil, floor
from pathlib import Path

import numpy as np

from .curves import AXES, OUTCOMES, common_budget
from .figures import BLUE, GRAY, INK, LINE, MINT, MUTED, RUST, Chart, read_fixed
from .protocol import checkpoints, read_protocol
from .public_records import export
from .statistics import paired

PAIRS = (("a", "b"), ("d", "c"))
SEEDS = (101041, 101073, 101097)
DASH = 'stroke-dasharray="7 4"'


def load_series(folder):
    ids, series = read_fixed(folder, "training")
    runs = defaultdict(list)
    p = read_protocol()
    last = []
    for job, meta in ids.items():
        arm = meta["design"]["arm"]
        seed = meta["seed"]
        if arm not in "abcd" or len(arm) != 1 or seed not in SEEDS:
            continue
        if meta["design"]["stage"] not in (3, 4):
            raise ValueError("unexpected stage")
        for q in series[job]:
            if (
                q["arm"] != arm
                or int(q["train_seed"]) != seed
                or int(q["censored"])
                or q["added_decisions"] != q["added_drops"]
                or q["total_decisions"] != q["total_drops"]
            ):
                raise ValueError("different validation contract")
            row = dict(epoch=int(q["epoch"]), scores=q["scores"])
            row.update({k: float(q[k]) for k in (*AXES, *OUTCOMES)})
            runs[arm, seed].append(row)
        last.append(meta["design"]["end_epoch"])
    final = max(last)
    schedule = checkpoints(p, final)
    for key in ((arm, seed) for arm in "abcd" for seed in SEEDS):
        series = runs[key]
        series.sort(key=lambda x: x["epoch"])
        if [q["epoch"] for q in series] != schedule:
            raise ValueError("missing model or observation")
        for q in series:
            added = q["epoch"] * p["decision_batch"]
            pre = p["stage_epochs"][2] * p["decision_batch"] if key[0] in "ab" else 0
            if q["added_decisions"] != added or q["total_decisions"] != added + pre:
                raise ValueError("different decision totals")
    return runs


def fixed(runs):
    out = []
    for left, right in PAIRS:
        block = []
        for stage in zip(
            *(runs[a, s] for a in [left, right] for s in SEEDS), strict=True
        ):
            steps = {q["added_decisions"] for q in stage}
            if len(steps) != 1:
                raise ValueError("unpaired time step")
            scores = np.stack([q["scores"] for q in stage]).reshape(2, len(SEEDS), -1)
            if scores.shape[-1] != 20 or not np.isfinite(scores).all():
                raise ValueError("incomplete panel")
            if not block and not np.array_equal(scores[0], scores[1]):
                raise ValueError("different initial policy")
            means = list(map(float, scores.mean(axis=(1, 2))))
            medians = list(map(float, np.median(scores, axis=(1, 2))))
            block.append(
                dict(
                    epoch=stage[0]["epoch"],
                    added=int(steps.pop()),
                    mean=means,
                    median=medians,
                    top=[
                        float(np.mean([q["top"] for q in batch]))
                        for batch in (stage[:3], stage[3:])
                    ],
                    clear=[
                        float(np.mean([q["clear_per_1000"] for q in batch]))
                        for batch in (stage[:3], stage[3:])
                    ],
                    **paired(*scores),
                )
            )
        out.append(dict(base=left, new=right, observations=block))
    return out


def budget_curve(runs, left, right, axis):
    group = [runs[a, s] for a in [left, right] for s in SEEDS]
    report = common_budget(group, axis)
    if not report or report["last"] <= report["first"]:
        raise ValueError("no common observations")
    l, h = report["first"], report["last"]
    ticks = sorted({q[axis] for r in group for q in r if l <= q[axis] <= h})
    lines = []
    for arm in (left, right):
        selected = []
        area = []
        for s in SEEDS:
            series = runs[arm, s]
            x = [q[axis] for q in series]
            k = np.searchsorted(x, ticks, side="right") - 1
            y = np.array([q["mean"] for q in series])
            if min(k) < 0 or x[-1] < h:
                raise ValueError("extrapolation")
            selected.append(y[k])
            area.append(float(np.diff(ticks) @ y[k[:-1]] / (h - l)))
        lines.append(np.mean(selected, axis=0).tolist())
        j = 0 if arm == left else len(SEEDS)
        expected = [
            v["normalized_auc"]["mean"] for v in report["runs"][j : j + len(SEEDS)]
        ]
        if not np.allclose(expected, area):
            raise ValueError("area mismatch")
    return dict(
        axis=axis,
        ticks=ticks,
        curves=lines,
        auc=[float(np.diff(ticks) @ np.asarray(x[:-1]) / (h - l)) for x in lines],
        interval=[l, h],
    )


def stairs(xs, ys):
    if len(xs) != len(ys) or not len(xs) or any(a >= b for a, b in zip(xs, xs[1:])):
        raise ValueError("invalid observation times")
    pts = [(xs[0], ys[0])]
    for i in range(1, len(xs)):
        pts.extend([(xs[i], ys[i - 1]), (xs[i], ys[i])])
    return pts


def limits(values, step):
    lo = floor(min(values) / step) * step
    hi = ceil(max(values) / step) * step
    return lo, max(lo + step, hi)


def header(g, left, i, base, new, sub):
    text = ("사전학습에서 연장", "처음부터 학습")[i]
    g.text(left, 131, text, 18, bold=True)
    for j, (key, role, color) in enumerate(
        zip((base, new), ("점수", "공간 보정"), (BLUE, RUST), strict=True)
    ):
        x = left + 217 + 125 * j
        g.line(x, 125, x + 27, 125, color, 2.5, DASH if j else "")
        g.text(x + 34, 131, key.upper() + "  " + role, 14, fill=color, bold=True)
    g.text(left, 158, sub, 14, fill=MUTED)


def axis_frame(g, x, y, w, h, lo, hi, step, caption):
    g.text(x, y - 14, caption, 14, bold=True)

    def sy(v):
        return y + h * (hi - v) / (hi - lo)

    for value in range(lo, hi + 1, step):
        yy = sy(value)
        g.line(x, yy, x + w, yy, GRAY if value == 0 else LINE, 1.4 if value == 0 else 1)
        g.text(x - 11, yy + 5, f"{value:,}", 13, fill=MUTED, anchor="end")
    return sy


def draw_series(g, xs, values, sy):
    for i, color in enumerate((BLUE, RUST)):
        ys = [sy(v) for v in values[i]]
        g.path(stairs(xs, ys), color, 2.3, extra=DASH if i else "")
        for x, y in zip(xs, ys, strict=True):
            if i:
                g.rect(x - 2.2, y - 2.2, 4.4, 4.4, color)
            else:
                g.circle(x, y, 2.25, color)


def outcomes(results):
    g = Chart(
        1160,
        892,
        "장기 PPO의 고정 검증 원점수",
        "학습 시드 3개 × 공통 환경 20개  ·  각 점은 실제 검증 60판  ·  가로축은 추가 결정 수와 투하 수",
        "왼쪽은 사전학습 후 분기, 오른쪽은 새 초기화. 아래의 보상 변경 효과는 공간 보정군 점수에서 점수 전용군 점수를 뺀 값이다.",
    )
    values = [
        v
        for pair in results
        for r in pair["observations"]
        for k in ("mean", "median")
        for v in r[k]
    ]
    lo, hi = limits(values, 200)
    lim = max(
        100,
        ceil(
            max(
                abs(v)
                for pair in results
                for q in pair["observations"]
                for v in q["ci"]
            )
            / 100
        )
        * 100,
    )
    for i, pair in enumerate(results):
        key = pair["new"].upper() + "−" + pair["base"].upper()
        rows = pair["observations"]
        end = rows[-1]
        x = 92 + i * 557
        w = 465
        xs = [x + w * r["added"] / end["added"] for r in rows]
        header(
            g,
            x,
            i,
            pair["base"],
            pair["new"],
            f"마지막 {key}  {end['delta']:+.1f}점    [ {end['ci'][0]:+.1f}, {end['ci'][1]:+.1f} ]",
        )
        for j, (metric, title) in enumerate(
            [("mean", "평균 점수"), ("median", "중앙값")]
        ):
            y = 205 + j * 197
            sy = axis_frame(
                g, x, y, w, 144, lo, hi, 200 if hi - lo <= 800 else 400, title
            )
            draw_series(g, xs, np.array([q[metric] for q in rows]).T, sy)
        step = lim if lim % 2 else lim // 2
        sy = axis_frame(
            g, x, 601, w, 166, -lim, lim, step, f"평균차 {key}  ·  95% 구간"
        )
        upper = stairs(xs, [sy(r["ci"][1]) for r in rows])
        lower = stairs(xs, [sy(r["ci"][0]) for r in rows])
        g.path(upper + lower[::-1], "none", 0, fill="#cbe7e3", extra='opacity=".85"')
        g.line(x, sy(0), x + w, sy(0), MUTED, 1.2, DASH)
        g.path(stairs(xs, [sy(q["delta"]) for q in rows]), MINT, 2.2)
        for xx, q in zip(xs, rows, strict=True):
            g.circle(xx, sy(q["delta"]), 2.25, MINT)
        for m in range(5):
            at = end["added"] * m / 4
            g.text(
                x + w * m / 4,
                792,
                f"{at / 10000:.0f}만" if m else "0",
                13,
                fill=MUTED,
                anchor="middle",
            )
    g.line(34, 819, 1126, 819)
    g.text(
        34,
        847,
        "선은 다음 검증까지 직전 관측값을 유지한다. 검증 사이의 실제 점수는 관측되지 않았다.",
        15,
        fill=INK,
    )
    g.text(
        34,
        871,
        "구간은 학습 시드와 환경 시드의 짝을 보존해 10,000회 재표집했다. 같은 20판을 반복 평가해 독립적인 최종 시험과 구별한다.",
        14,
        fill=MUTED,
    )
    return g.finish()


def efficiency(runs):
    axes = (
        ("total_decisions", 10000, "총 결정·투하 수 (만 회)"),
        ("added_ticks", 1e6, "추가 물리 틱 (백만)"),
        ("elapsed_s", 60, "추가 학습 시간 (분)"),
    )
    g = Chart(
        1160,
        922,
        "같은 계산량에서 비교한 평균 원점수",
        "공통 관측 구간에서 직전 검증값을 유지한 학습 곡선  ·  각 그래프 우측 수치는 곡선 면적을 구간 길이로 나눈 점수",
        "점수 전용군과 공간 보정군을 각자 동일한 예산 안에서 비교한다. 각 행에서 추가 시간, 물리 틱과 총 훈련량을 구분한다.",
    )
    lo, hi = limits([r["mean"] for group in runs.values() for r in group], 200)
    for i, (a, b) in enumerate(PAIRS):
        x = 92 + 557 * i
        w = 465
        header(
            g,
            x,
            i,
            a,
            b,
            "추가 학습은 같은 부모 정책에서 시작"
            if not i
            else "두 군의 첫 정책은 시드별로 일치",
        )
        for j, (axis, scale, title) in enumerate(axes):
            data = budget_curve(runs, a, b, axis)
            l, h = data["interval"]
            xs = [x + w * (t - l) / (h - l) for t in data["ticks"]]
            y = 208 + 223 * j
            sy = axis_frame(
                g, x, y, w, 151, lo, hi, 200 if hi - lo <= 800 else 400, title
            )
            for k, (arm, color) in enumerate(((a, BLUE), (b, RUST))):
                g.text(
                    x + w - 94 + 94 * k,
                    y - 14,
                    f"{arm.upper()} {data['auc'][k]:,.1f}",
                    14,
                    fill=color,
                    anchor="end",
                    bold=True,
                )
                g.path(
                    stairs(xs, [sy(v) for v in data["curves"][k]]),
                    color,
                    2.2,
                    extra=DASH if k else "",
                )
            for m in range(5):
                v = (l + (h - l) * m / 4) / scale
                g.text(
                    x + w * m / 4, y + 174, f"{v:.1f}", 13, fill=MUTED, anchor="middle"
                )
    g.line(34, 854, 1126, 854)
    g.text(
        34,
        884,
        "학습 시드 3개와 두 군이 모두 관측된 범위만 사용했다. 맨 위 행은 사전학습 99.94만 회를 포함하므로 두 열의 시작값이 다르다.",
        14,
        fill=MUTED,
    )
    return g.finish()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path, default=Path("../docs/research/v01"))
    args = ap.parse_args()
    runs = load_series(args.folder)
    rows = fixed(runs)
    export(args.folder / "training-contrasts.json", rows)
    export(args.folder / "training.svg", outcomes(rows))
    export(args.folder / "training-cost.svg", efficiency(runs))


if __name__ == "__main__":
    main()
