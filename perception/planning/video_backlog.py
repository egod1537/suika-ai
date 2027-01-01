"""Read and verify VX strategies offline. The registry has no scheduler entry points."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

from .candidate_backlog import PROJECT
from .candidate_backlog import REGISTRY as LEE

REGISTRY = PROJECT / "configs/experiments/video_backlog.json"
PAGE = PROJECT / "docs/experiments/next/VIDEO_BACKLOG.md"
STATES = {"analysis": "별도 분석", "related": "관련 자료", "planned": "계획"}
AREAS = {
    1: "조준",
    9: "탐색",
    16: "평가 함수",
    27: "관측",
    33: "학습",
    41: "평가",
    44: "종반",
}
HOSTS = {
    "www.youtube.com",
    "www.bilibili.com",
    "github.com",
    "raw.githubusercontent.com",
}


def original(row):
    return dict(id=row["id"], title=row["title"], **row["source"])


def fingerprint(rows):
    text = json.dumps(rows, separators=(",", ":"), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def check(data, source=None):
    if (
        set(data) != {"schema", "source", "scheduler_enabled", "links", "entries"}
        or data["schema"] != "classic-video-backlog-v1"
        or data["scheduler_enabled"] is not False
        or data["source"] != "docs/ai-video-study/other-candidates.json"
    ):
        raise ValueError("offline registry required")
    rows = data["entries"]
    if [q["id"] for q in rows] != [f"VX{i:02d}" for i in range(1, 51)]:
        raise ValueError("expected VX01 through VX50 once in order")
    ld = {q["id"] for q in json.loads(LEE.read_bytes())["entries"]}
    refs = []
    area = None
    for i, row in enumerate(rows, 1):
        area = AREAS.get(i, area)
        s = row["source"]
        if (
            set(row)
            != {"id", "title", "priority", "progress", "links", "next", "source"}
            or set(s)
            != {
                "area",
                "basis",
                "evidence",
                "proposal",
                "measure",
                "related",
                "references",
            }
            or s["area"] != area
            or row["progress"] not in STATES
            or type(row["priority"]) is not int
            or row["priority"] not in (1, 2, 3)
            or not all(
                x.strip()
                for x in (
                    row["title"],
                    row["next"],
                    s["basis"],
                    s["evidence"],
                    s["proposal"],
                    s["measure"],
                )
            )
            or not s["references"]
        ):
            raise ValueError("invalid strategy record")
        for labels, known in ((s["related"], ld), (row["links"], data["links"].keys())):
            if not labels or len(set(labels)) != len(labels) or set(labels) - known:
                raise ValueError("duplicate or missing mapping")
        for r in s["references"]:
            url = urlparse(r["url"])
            if (
                set(r) != {"author", "seconds", "url", "video"}
                or not r["author"]
                or not r["video"]
                or type(r["seconds"]) is not int
                or r["seconds"] < 0
                or url.scheme != "https"
                or url.netloc not in HOSTS
                or not r["url"].endswith((f"={r['seconds']}", f"={r['seconds']}s"))
            ):
                raise ValueError("invalid reference")
            refs.append(r)
    if len(refs) != 146 or len({r["video"] for r in refs}) != 47:
        raise ValueError("incomplete source list")
    if {k for q in rows for k in q["links"]} != set(data["links"]):
        raise ValueError("unused mapping")
    for ref in data["links"].values():
        local = (PROJECT.parent / ref).resolve()
        if not local.is_relative_to(PROJECT.parent) or not local.is_file():
            raise ValueError(f"missing file {ref}")
    for i, key in enumerate(("aim", "nudge", "bridge"), 1):
        row = rows[i - 1]
        plan = json.loads((REGISTRY.parent / f"vx0{i}.json").read_bytes())
        if (
            plan["id"] != row["id"]
            or plan["scheduler_enabled"] is not False
            or row["progress"] != "analysis"
            or key not in row["links"]
            or not set(plan["related"]) <= set(row["source"]["related"])
        ):
            raise ValueError("disconnected aiming study")
    if source is not None and [original(r) for r in rows] != source:
        raise ValueError("study handoff differs")
    return rows


def render(data):
    rows = check(data)
    counts = Counter(r["progress"] for r in rows)
    status = " · ".join(f"{v} {counts[k]}개" for k, v in STATES.items())
    priority = " · ".join(q["id"] for q in rows if q["priority"] == 1)
    lines = [
        "# 영상 연구의 추가 전략 50개",
        "",
        "[후보와 원문 전체](../../../configs/experiments/video_backlog.json) · [이동헌 전략 60개](LEE_BACKLOG.md) · [VX01~03 검증](SEARCH_CANDIDATES.md)",
        "",
        "영상 연구 노트 30절에서 받은 AI 영상 35편과 플레이·기술 해설 12편을 연결했다. 영상 47편의 출처 연결 146개를 원문 제목, 근거, 시험 방법, 측정 항목과 함께 보관한다. 같은 해설도 실험 조건에 따라 여러 항목에서 참조한다. 영상마다 다른 물리와 점수는 합산하지 않는다.",
        "",
        f"**등록 상태**  {status}",
        "",
        "별도 분석은 이 목록에서 직접 비교한 경우다. 관련 자료는 이미 있는 일부 조건이나 비교 도구에 연결했다. 계획 항목은 설계에 참고할 코드와 문서를 표시했다. 등록으로 실행한 Mac 작업은 0건이다. LD 항목을 대체하지 않는다.",
        "",
        f"**우선 검토**  {priority}",
        "",
        "1은 재생 기록이나 현재 자료로 안전과 후반 진입의 차이를 판단할 후보, 2는 대조 조건이나 표본을 더 마련할 후보, 3은 학습 방식과 환경을 따로 준비할 후보다. 이 순위는 연구 검토용이며 실행 순서를 바꾸지 않는다.",
        "",
        "VX35는 단계별 평가 가중치, VX36은 특정 과일에서 정책 교대, VX37은 희귀 상태에 대한 중간 과제다. VX42에서 실제 41칸과 512칸의 일부를 분리한다. VX03의 세 진입로 비교와 VX42의 전수 조사에는 영상 연구 측의 결과를 별도로 대조한다.",
    ]
    for i, q in enumerate(rows, 1):
        if i in AREAS:
            lines.extend(
                [
                    "",
                    f"## {AREAS[i]}",
                    "",
                    "| ID | 가설과 출처 | 순위 | 상태와 기존 자료 | 관련 LD | 다음 검증 |",
                    "|---|---|---:|---|---|---|",
                ]
            )
        s = q["source"]
        refs = " ".join(f"[{j}]({r['url']})" for j, r in enumerate(s["references"], 1))
        links = " · ".join(f"[{k}](../../../../{data['links'][k]})" for k in q["links"])
        related = "·".join(v[2:] for v in s["related"])
        lines.append(
            f"| {q['id']} | {q['title']} {refs} | {q['priority']} | {STATES[q['progress']]} · {links} | {related} | {q['next']} |"
        )
    lines += [
        "",
        "## 조회와 대조",
        "",
        "가설 옆 숫자는 출처 시점이다. 관련 LD 열의 숫자는 이동헌 전략 번호다. 각 출처가 보여 준 것과 시험할 가설은 JSON의 서로 다른 필드에 있다.",
        "",
        "폴더 `perception`에서 `python -m planning.video_backlog VX03 VX35 VX36 VX37`로 조회한다. `python -m planning.video_backlog --check`로 연결과 표를 확인한다. `--source 경로`를 더하면 원본 전체를 대조한다. 수정 후 `--render`로 표를 다시 만든다.",
        "",
        f"원본 필드를 키순으로 직렬화한 SHA-256은 `{fingerprint([original(q) for q in rows])}`이다.",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="*")
    parser.add_argument("--source", type=Path)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--render", action="store_true")
    options.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = json.loads(REGISTRY.read_bytes())
    rows = check(data, json.loads(args.source.read_bytes()) if args.source else None)
    if args.render:
        PAGE.write_text(render(data), encoding="utf8", newline="\n")
    if args.check and PAGE.read_text(encoding="utf8") != render(data):
        parser.error("stale page")
    index = {q["id"]: q for q in rows}
    for key in args.ids:
        if key.upper() not in index:
            parser.error(f"unknown ID {key}")
        print(json.dumps(index[key.upper()], indent=2, ensure_ascii=False))
    if not args.ids:
        refs = [r for q in rows for r in q["source"]["references"]]
        print(
            len(rows),
            "strategies",
            len(refs),
            "references",
            len({r["video"] for r in refs}),
            "videos",
            dict(Counter(q["progress"] for q in rows)),
            "offline",
        )


if __name__ == "__main__":
    main()
