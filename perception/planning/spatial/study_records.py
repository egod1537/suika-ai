"""Export selected measurements without actor weights, features or private paths."""

import argparse
from pathlib import Path

from perception.data.schemas import digest
from planning.long_horizon.public_records import export, subset

from .floor_clearance import gap
from .robustness import neighbourhood
from .selected import FIXTURE, PROFILE
from .stage_replay import read


def placements(folder):
    path = folder / "floor-clearance.json"
    data = read(path)
    spec = read(PROFILE)
    if (
        data["profile"] != digest(PROFILE)
        or data["geometry"]["width"] != spec["board_width"]
    ):
        raise ValueError("mismatched Classic profile")
    for q in data["rows"]:
        below = [b for b in q["small"] if b["below"]]
        if (
            len(below) != q["below"]
            or sum(b["gap"] >= 0 for b in below) != q["nonintruding"]
            or sum(b["gap"] < 0 and not b["below"] for b in q["small"])
            != q["outside_intruders"]
            or any(
                abs(b["gap"] - gap(b["x"], b["y"], b["r"], q["ideal"])) > 1e-9
                for b in q["small"]
            )
        ):
            raise ValueError("different disk geometry")
    return dict(**data, danger_line=spec["danger_line"], source_sha=digest(path))


def selected(folder):
    path = folder / "ai-study/robustness.json"
    r = read(path)
    if (
        r["profile"] != digest(PROFILE)
        or r["fixture"] != digest(FIXTURE)
        or r["usage"] != "selected-training-only"
        or neighbourhood(r["local"]) != r["neighbourhood"]
        or sum(q["success"] and q["survived_384"] for q in r["local"]) != r["alive"]
        or sum(q["success"] for q in r["local"]) != r["cycles"]
    ):
        raise ValueError("different selected sample")
    labels = (
        "delay",
        "x",
        "first_clear",
        "score",
        "success",
        "survived_384",
        "through",
        "end",
    )
    return dict(
        **subset(r, ("usage", "profile", "fixture", "cycles", "alive", "collisions")),
        source_sha=digest(path),
        local=[subset(q, ("offset", *labels)) for q in r["local"]],
        bins=[subset(q, ("action", *labels)) for q in r["bins"]],
        reference=[
            q
            for q in r["neighbourhood"]
            if (q["offset"], q["delay"]) in ((0, 28), (-5, 17))
        ],
    )


def terminal(folder):
    grid = read(folder / "terminal-64.json")
    pairs = read(folder / "terminal-pairs.json")
    rank = read(folder / "terminal-rank.json")
    if (
        rank["files"]["terminal-pairs.json"] != digest(folder / "terminal-pairs.json")
        or not grid["files"].items() <= pairs["files"].items() <= rank["files"].items()
        or grid["summary"]["n"] != pairs["summary"]["games"]
        or grid["summary"]["waits"]["28"]["any"]
        != sum(q["first_live"] > 0 for q in pairs["rows"])
        or pairs["summary"]["witnesses"] != pairs["summary"]["replayed"]
        or rank["summary"]["cases"] != grid["summary"]["predicted_survival"]
    ):
        raise ValueError("different final-move sample")
    return dict(
        usage="retrospective observed losses only",
        files=rank["files"],
        first=grid["summary"],
        first_candidates=grid["confusion"],
        pairs=pairs["summary"],
        ranking=rank["summary"],
        outcomes=pairs["rows"],
        missed_deaths=rank["rows"],
    )


def movement(folder):
    path = folder / "strawberry.json"
    data = read(path)
    if data["matched"] != 90 or data["files"][PROFILE.name] != digest(PROFILE):
        raise ValueError("different moving-target sample")
    grids = {}
    for n in (64, 512):
        g = data["grids"][str(n)]
        rows = g["rows"]
        if [q["bin"] for q in rows] != list(range(n)):
            raise ValueError("different moving-target grid")
        if g["summary"]["live"] != [q["bin"] for q in rows if q["alive_28"]]:
            raise ValueError("different live bins")
        grids[str(n)] = dict(
            **subset(g, ("inputs", "summary")),
            scores=[q["second_score"] for q in rows],
            live={
                str(t): [q["bin"] for q in rows if q[f"live_{t}"]]
                for t in (0, 16, 28, 55)
            },
        )
    return dict(
        usage="selected strawberry drop only, preceding positions unchanged",
        **subset(
            data, ("seed", "files", "original", "alive_by_delay", "matched", "local")
        ),
        grids=grids,
        source_sha=digest(path),
    )


def studies(folder):
    files = {}

    def take(name, *fields):
        path = folder / (name + ".json")
        v = read(path)
        files[name] = digest(path)
        return subset(v, fields) if fields else v

    games = take("study03")
    stage = take("stage-study", "pooled", "comparison", "source", "supports")
    schedule = take("schedule-audit")
    history = take("drop-ancestry-64", "totals", "profile", "games", "csv", "arm")
    intervals = take("intervals-64")
    pinch = take("ai-study/pinch", "spec", "late")
    sample = take(
        "ai-study/selected-sweep",
        "usage",
        "conditions",
        "board_hash",
        "summary",
        "profile",
        "fixture",
        "delays",
        "positions",
        "pairs",
    )
    if (
        stage["pooled"]["games"] != 1536
        or stage["pooled"]["seeds"] != 128
        or games["spec"]["csv"] != stage["source"]["csv"]
        or len(
            {
                history["csv"],
                intervals["csv"],
                pinch["spec"]["source"],
                schedule["scores"],
                games["spec"]["csv"],
            }
        )
        != 1
        or sample["fixture"] != digest(FIXTURE)
        or sample["profile"] != digest(PROFILE)
        or sample["usage"] != "selected-training-only"
    ):
        raise ValueError("incompatible studies")
    methods = {}
    for name in ("boundary", "contact"):
        trials = take("ai-study/" + name)
        if trials["usage"] != sample["usage"] or any(
            q["calls"] > 64 for q in trials["runs"]
        ):
            raise ValueError("different example budget")
        methods[name] = [
            subset(
                q,
                (
                    "hold",
                    "mode",
                    "first_calls",
                    "second_calls",
                    "local_calls",
                    "calls",
                    "action",
                    "second",
                    "coarse",
                ),
            )
            for q in trials["runs"]
        ]
    return dict(
        files=files,
        usage="exploratory, paired within each panel only",
        selected=sample,
        methods=methods,
        pinch=pinch,
        replay_64=games,
        stages_64=stage,
        ancestry_64=history,
        intervals_64=intervals,
        corners=take("stage-corner"),
        schedule=schedule,
        policy_timing=take("motion-probe-128"),
        policy_stages=take("stage-motion", "pooled", "comparison", "source"),
        intervals_512=take(
            "intervals-512-1000",
            "summary",
            "sample",
            "seeds",
            "profile",
            "slots",
            "changed",
        ),
        edge_64=take("paired-edge-64"),
        edge_512=take("paired-edge-512", "report", "excluded", "profile"),
        replies=take("reply-cases", "summary", "reference", "source"),
    )


def routes(folder):
    path = folder / "large-routes.json"
    report = read(path)
    if report["profile"] != digest(PROFILE):
        raise ValueError("different route profile")
    out = []
    for r in report["rows"]:
        if (
            not r["marks"]
            or r["marks"][0]["turn"] != r["from_turn"]
            or any(
                t["merge_tick"] is not None and t["merge_tick"] != t["last"]["tick"] + 1
                for t in r["pairs"]
            )
        ):
            raise ValueError("missing approach")
        out.append({k: v for k, v in r.items() if k != "marks"})
    return dict(
        **subset(report, ("files", "profile", "bounds")),
        source_sha=digest(path),
        rows=out,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    ap.add_argument("--output", type=Path, default=Path("../docs/research/v01"))
    args = ap.parse_args()
    export(args.output / "floor.json", placements(args.folder))
    export(args.output / "robustness.json", selected(args.folder))
    export(args.output / "terminal.json", terminal(args.folder))
    export(args.output / "strawberry.json", movement(args.folder))
    export(args.output / "study.json", studies(args.folder))
    export(args.output / "routes.json", routes(args.folder))


if __name__ == "__main__":
    main()
