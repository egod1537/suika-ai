"""Contrast plots based on paired clean-policy results, with separate spatial labels."""

import argparse
from math import ceil
from pathlib import Path

from .curves import read
from .figures import BLUE, INK, LINE, MINT, MUTED, RUST, Chart
from .panel_audit import CLEAN, arms, release
from .public_records import export

TITLES = {
    "fresh-p3": "P3 새 검증",
    "fresh-p4": "P4 새 검증",
    "fresh-spatial": "공간 전략 새 검증",
    "locked": "최종 시험",
}


def display(tag):
    if "-" in tag:
        return tag.split("-")[0].upper()
    if tag == "s0":
        return "S0"
    return f"P{tag[1]} {tag[0].upper()}"


def label(name):
    base, new = arms(name)
    return display(new) + " − " + display(base)


def signed(n):
    return f"{n:+.1f}".replace("-", "−") if abs(n) >= 0.05 else "0.0"


def forest(rows, report, title):
    if not rows or len({r["environment_seeds"] for r in rows}) != 1:
        raise ValueError("one complete panel required")
    seeds = rows[0]["environment_seeds"]
    means = [
        report["pairs"][r["pair"]]["effects"]["score"]["per_train_seed"] for r in rows
    ]
    maximum = max(
        abs(x)
        for data, m in zip(rows, means, strict=True)
        for x in [*m, data["low"], data["high"]]
    )
    stride = max(10, 10 * ceil(maximum / 30))
    radius = stride * 3
    width = 1110
    y_end = 151 + len(rows) * 65
    g = Chart(
        width,
        y_end + 108,
        f"{title}의 원점수 차이",
        f"같은 환경 {seeds}판씩 비교   ·   작은 원은 학습 시드별 차이   ·   큰 원과 가로선은 평균과 95% 구간",
        "왼쪽 조건에서 오른쪽 조건을 뺀 평균 점수와 학습 시드별 결과다. "
        + " ".join(
            f"{label(r['pair'])} {signed(r['delta'])}점, {signed(r['low'])}에서 {signed(r['high'])}점."
            for r in rows
        ),
    )
    center = 499

    def x(q):
        return center + 236 * q / radius

    g.text(34, 126, "비교", 15, bold=True)
    g.text(204, 126, "학습 시드", 14, anchor="middle", bold=True)
    g.text(center, 126, "평균차와 95% 구간", 15, anchor="middle", bold=True)
    g.text(814, 126, "점수차", 14, anchor="end", bold=True)
    g.text(952, 126, "95% 구간", 14, anchor="end", bold=True)
    g.text(1075, 126, "양수 시드", 14, anchor="end", bold=True)
    for tick in range(-radius, radius + 1, stride):
        g.line(
            x(tick),
            144,
            x(tick),
            y_end,
            INK if tick == 0 else LINE,
            1.5 if tick == 0 else 1,
        )
        g.text(
            x(tick),
            y_end + 23,
            f"{tick:+}" if tick else "0",
            13,
            anchor="middle",
            fill=MUTED,
        )
    for i, (r, sub) in enumerate(zip(rows, means, strict=True)):
        y = 178 + 65 * i
        k = r["training_seeds"]
        if len(sub) != k or not 0 <= r["positive_training"] <= k:
            raise ValueError("mismatched paired seeds")
        g.line(34, y - 39, 1076, y - 39, LINE)
        g.text(34, y + 6, label(r["pair"]), 16, bold=True)
        g.text(204, y + 6, k, 15, anchor="middle")
        g.line(x(r["low"]), y - 5, x(r["high"]), y - 5, BLUE, 3)
        for v in (r["low"], r["high"]):
            g.line(x(v), y - 11, x(v), y + 1, BLUE, 2)
        g.circle(x(r["delta"]), y - 5, 6, INK)
        for j, u in enumerate(sub):
            g.circle(x(u), y + 9 + (j - (k - 1) / 2) * 3, 3.4, MINT)
        g.text(814, y + 5, signed(r["delta"]), 16, anchor="end", bold=True)
        g.text(
            952, y + 5, f"[{signed(r['low'])}, {signed(r['high'])}]", 14, anchor="end"
        )
        g.text(1075, y + 5, f"{r['positive_training']} / {k}", 15, anchor="end")
    g.line(34, y_end, 1076, y_end, LINE)
    g.text(
        34,
        y_end + 57,
        "왼쪽 조건에서 오른쪽 조건을 뺀 값이다. 세로선 0은 점수 차이가 없음을 뜻한다.",
        14,
    )
    g.text(
        34,
        y_end + 82,
        "학습 시드와 공통 환경 시드를 짝지어 10,000회 재표집했다. 각 구간에는 다중 비교 보정을 적용하지 않았다.",
        14,
        fill=MUTED,
    )
    return g.finish()


def chart_steps(curve):
    """Draw the Kaplan–Meier steps only through the observed horizon."""
    if not curve or curve[0][0:2] != [0, 1.0]:
        raise ValueError("missing survival origin")
    out = [(0, 1.0)]
    for drops, p, *_ in curve[1:]:
        if drops <= out[-1][0] or not 0 <= p <= out[-1][1]:
            raise ValueError("invalid survival curve")
        out.extend([(drops, out[-1][1]), (drops, p)])
    return out


def survival_at(curve, t):
    if t < 0 or t > curve[-1][0]:
        return None
    return next(prob for turn, prob, *_ in reversed(curve) if turn <= t)


def milestones(g, y, tags, report):
    g.text(590, y, "투하 횟수별 생존율", 16, bold=True)
    points = (100, 150, 200, 225)
    tags = sorted(tags)
    gap = min(29, 170 / len(tags))
    g.text(590, y + 29, "정책", 14, fill=MUTED)
    for j, t in enumerate(points):
        g.text(764 + 96 * j, y + 29, f"{t}수", 14, anchor="end", fill=MUTED)
    g.line(590, y + 38, 1060, y + 38)
    for i, tag in enumerate(tags):
        row = y + 33 + (i + 1) * gap
        suffix = f" · {tag[-1]}시드" if "-" in tag else ""
        g.text(590, row, display(tag) + suffix, 14, bold=True)
        curve = report["arms"][tag]["survival"]["curve"]
        for j, t in enumerate(points):
            value = survival_at(curve, t)
            shown = f"{100 * value:.1f}%" if value is not None else "—"
            g.text(764 + 96 * j, row, shown, 14, anchor="end")


def survival_grid(rows, report, title):
    if not rows:
        raise ValueError("no contrasts")
    h = max(
        report["arms"][a]["survival"]["horizon"] for r in rows for a in arms(r["pair"])
    )
    step = max(1, 25 * ceil(h / 100))
    height = 128 + 255 * ceil(len(rows) / 2)
    g = Chart(
        1110,
        height + 80,
        f"{title}의 투하 후 생존율",
        "실선은 비교 정책, 점선은 기준 정책이다. 정책별 마지막 관측까지만 그렸다.",
        "동일한 시작 시드에서 각 투하 후 게임을 계속할 확률이다. 시드가 같은 학습과 환경을 같은 수만큼 반영했다.",
    )
    for i, r in enumerate(rows):
        left = 87 + (i % 2) * 537
        top = 177 + 255 * (i // 2)
        base, new = arms(r["pair"])

        def x(t):
            return left + 433 * t / (step * 4)

        def y(p):
            return top + 150 * (1 - p)

        g.line(left - 38, top - 37, left - 9, top - 37, MINT, 3)
        g.text(left, top - 32, display(new), 16, bold=True)
        g.line(
            left + 81,
            top - 37,
            left + 110,
            top - 37,
            RUST,
            2.5,
            'stroke-dasharray="6 4"',
        )
        g.text(left + 119, top - 32, display(base), 16, bold=True)
        count = r["training_seeds"] * r["environment_seeds"]
        censored = r["censored_new"] + r["censored_base"]
        g.text(
            left + 433,
            top - 32,
            f"각 {count}판  ·  검열 합계 {censored}판",
            13,
            anchor="end",
            fill=MUTED,
        )
        for q in (0, 0.5, 1):
            g.line(left, y(q), left + 433, y(q), LINE)
            g.text(left - 8, y(q) + 5, f"{q * 100:.0f}%", 13, anchor="end", fill=MUTED)
        for t in range(0, step * 4 + 1, step):
            g.line(x(t), top, x(t), top + 150, LINE)
            g.text(x(t), top + 171, t, 13, anchor="middle", fill=MUTED)
        for a, c, dash in [(new, MINT, ""), (base, RUST, 'stroke-dasharray="6 4"')]:
            pts = chart_steps(report["arms"][a]["survival"]["curve"])
            g.path([(x(t), y(p)) for t, p in pts], c, 2.5, extra=dash)
    if len(rows) % 2:
        milestones(g, height - 238, {t for r in rows for t in arms(r["pair"])}, report)
    g.line(34, height, 1076, height, LINE)
    g.text(
        34,
        height + 30,
        "가로축은 투하 횟수다. 정상 게임오버만 종료 사건으로 세고 행정 한도에서 끝난 판은 그 시점에 검열한다.",
        14,
    )
    g.text(
        34,
        height + 56,
        "한 정책이 여러 비교에 나타나면 같은 경기를 다시 표시한다. 비교별 판 수를 합산해 독립 표본으로 세지 않는다.",
        14,
        fill=MUTED,
    )
    return g.finish()


def publish(folder, name):
    rows = release(folder, name)
    report = read(folder / (name + ".json"))
    for spatial in (False, True):
        if name != "locked" and spatial != (name == "fresh-spatial"):
            continue
        selected = [r for r in rows if (r["pair"].count("-") == 2) == spatial]
        tag = name + ("-spatial" if spatial and name == "locked" else "")
        title = TITLES[name]
        if name == "locked":
            title += " · 공간 전략" if spatial else " · 장기 PPO"
        for suffix, fn in [("contrasts", forest), ("survival", survival_grid)]:
            export(folder / f"{tag}-{suffix}.svg", fn(selected, report, title))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", choices=CLEAN)
    parser.add_argument("--folder", type=Path, default=Path("../docs/research/v01"))
    args = parser.parse_args()
    publish(args.folder, args.label)
