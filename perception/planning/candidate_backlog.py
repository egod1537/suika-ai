"""Inspect the Lee training backlog offline. No job submission or runtime imports."""

import argparse
import json
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
REGISTRY = PROJECT / "configs/experiments/lee_backlog.json"
PAGE = PROJECT / "docs/experiments/next/LEE_BACKLOG.md"
ROLES = {"candidate": "단위 실험", "diagnostic": "평가·진단", "combined": "통합"}
PROGRESS = {
    "planned": "계획",
    "reference": "기존 대조군",
    "related": "관련 자료",
    "functional": "기능 검증",
    "analysis": "별도 분석",
}
SECTIONS = {
    1: "목표, 규칙과 학습 순서",
    9: "물체 입력과 관계망",
    25: "입력 결합, 위치 선택과 가치",
    39: "배치 습관과 대조",
    48: "위험 검증, 탐색과 재학습",
    57: "첫 더블, 반복과 통합",
}
FIELDS = ("id", "title", "role")


def original(row):
    return {**{k: row[k] for k in FIELDS}, **row["source"]}


def check(data, source=None):
    if (
        data["schema"] != "classic-lee-backlog-v1"
        or data["scheduler_enabled"] is not False
    ):
        raise ValueError("backlog must be offline")
    rows = data["entries"]
    if [r["id"] for r in rows] != [f"LD{i:02d}" for i in range(1, 61)]:
        raise ValueError("expected LD01 through LD60 in order")
    if (
        Counter(r["role"] for r in rows)
        != {"candidate": 45, "diagnostic": 14, "combined": 1}
        or rows[-1]["role"] != "combined"
    ):
        raise ValueError("unexpected roles")
    if {r["source"]["chapter"] for r in rows[:-1]} != set(range(1, 16)) or rows[-1][
        "source"
    ]["chapter"] != 0:
        raise ValueError("expected 15 chapters and the synthesis")
    for r in rows:
        s = r["source"]
        if set(r) != {*FIELDS, "progress", "links", "next", "source"} or set(s) != {
            "chapter",
            "seconds",
            "url",
            "area",
            "evidence",
            "proposal",
            "measure",
            "stage",
            "related",
        }:
            raise ValueError("unexpected record fields")
        if (
            s["url"] != f"https://www.youtube.com/watch?v=Z3_GzZGXbK8&t={s['seconds']}s"
            or not all(
                str(v).strip()
                for v in [
                    r["title"],
                    r["next"],
                    s["proposal"],
                    s["measure"],
                    s["evidence"],
                ]
            )
        ):
            raise ValueError(f"missing evidence for {r['id']}")
        if r["progress"] not in PROGRESS or bool(r["links"]) == (
            r["progress"] == "planned"
        ):
            raise ValueError(f"invalid progress for {r['id']}")
        if (
            len(set(r["links"])) != len(r["links"])
            or set(r["links"]) - data["links"].keys()
        ):
            raise ValueError("invalid reference")
    for ref in data["links"].values():
        local = (PROJECT.parent / ref).resolve()
        if not local.is_relative_to(PROJECT.parent) or not local.is_file():
            raise ValueError(f"missing file {ref}")
    if source is not None and [original(r) for r in rows] != source:
        raise ValueError("study handoff differs")
    return rows


def render(data):
    rows = check(data)
    counts = Counter(q["progress"] for q in rows)
    summary = " · ".join(f"{v} {counts[k]}개" for k, v in PROGRESS.items())
    lines = [
        "# 이동헌 영상 기반 학습 후보 60개",
        "",
        "[학습 후보 원본](../../../configs/experiments/lee_backlog.json) · [A05S 검증](EDGE_ATTENTION.md) · [공간 실험](../../../../STRATEGY_BENCHMARK.md) · [장기 학습](../../../../LONG_HORIZON_BENCHMARK.md)",
        "",
        "LD01부터 LD60까지 단위 실험 45개, 평가·진단 14개, 통합 1개를 등록했다. ID를 누르면 해당 영상 시점으로 이동한다. 전체 제안과 측정 항목은 JSON에 보존했다. 출처는 영상 연구팀의 15개 챕터 정리와 통합 제안이다. 원본 코드나 훈련 결과의 재현을 전제하지 않는다.",
        "",
        f"**등록 시점의 근거**  {summary}",
        "",
        "기존 대조군은 재사용할 모델을, 관련 자료는 관찰·사례를 뜻한다. 기능 검증은 모델의 동작만 확인했다. 별도 분석은 저장된 판과 탐색 실험에 연결한다. 모든 항목에 다음 검증이 남아 있다. 등록으로 제출된 Mac 작업은 0건이다. 실행 설정과 기존 실험 순서는 유지한다.",
        "",
        "배치 습관은 대조가 필요한 가설로 다룬다. 실제 종료와 유일한 생존 수, 확인된 다음 과일, 첫 수박 쌍 제거와 반복 제거를 구분한다. LD60은 단위 비교를 거쳐 단계별로 합칠 계획이다.",
    ]
    for i, r in enumerate(rows, 1):
        if i in SECTIONS:
            lines.extend(
                [
                    "",
                    f"## {SECTIONS[i]}",
                    "",
                    "| ID | 항목 | 역할 | 등록 시점 | 연결 자료 | 다음 검증 |",
                    "|---|---|---|---|---|---|",
                ]
            )
        refs = (
            " · ".join(f"[{k}](../../../../{data['links'][k]})" for k in r["links"])
            or "—"
        )
        lines.append(
            f"| [{r['id']}]({r['source']['url']}) | {r['title']} | {ROLES[r['role']]} | {PROGRESS[r['progress']]} | {refs} | {r['next']} |"
        )
    lines.extend(
        [
            "",
            "## 조회와 검산",
            "",
            "`perception` 폴더에서 `python -m planning.candidate_backlog LD18 LD19 LD21`로 항목을 조회한다. `python -m planning.candidate_backlog --check`로 ID, 구성, 출처, 코드 연결과 표를 검사한다. 별도의 전달 파일이 있으면 `--source 경로`를 더해 모든 원본 필드를 대조한다. 후보 파일을 수정한 뒤에는 `--render`로 이 표를 다시 만든다.",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ids", nargs="*")
    p.add_argument("--source", type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true")
    group.add_argument("--render", action="store_true")
    args = p.parse_args()
    data = json.loads(REGISTRY.read_bytes())
    rows = check(data, json.loads(args.source.read_bytes()) if args.source else None)
    if args.render:
        PAGE.write_text(render(data), encoding="utf8", newline="\n")
    if args.check and PAGE.read_text(encoding="utf8") != render(data):
        p.error("stale backlog page")
    if args.ids:
        index = {r["id"]: r for r in rows}
        for raw in args.ids:
            if raw.upper() not in index:
                p.error(f"unknown ID {raw}")
            print(json.dumps(index[raw.upper()], ensure_ascii=False, indent=2))
    else:
        print(
            len(rows),
            dict(Counter(r["role"] for r in rows)),
            dict(Counter(r["progress"] for r in rows)),
            "offline",
        )


if __name__ == "__main__":
    main()
