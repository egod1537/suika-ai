"""Release auditable evaluation tables without copying models, actions or credentials."""

import argparse
from pathlib import Path

import numpy as np

from perception.data.schemas import digest
from planning.spatial.config import NAMES
from planning.spatial.stages import TARGETS

from .curves import read
from .freeze import ANALYSIS, CORE, FOLDER, PROTOCOL
from .panel_data import SENSORS, read_panel
from .panels import analyze
from .public_records import check_ids, export, subset, table
from .stage_gate import campaign

LABELS = {
    "fresh-p3": ("stage", 2),
    "fresh-p4": ("stage", 3),
    "fresh-spatial": ("stage", 2),
    "locked": ("test", 0),
    "sensor": ("sensor", 0),
}
FIELDS = (
    "episode",
    "seed",
    "score",
    "drops",
    "decisions",
    "ticks",
    "waits",
    "watermelon",
    "first_high_stage_drop",
    "first_clear_drop",
    "second_clear_drop",
    "first_clear_tick",
    "first_corner_drop",
    "number_removed",
    "max_tier",
    "merges",
    "longest_chain",
    "same_drop_extensions",
    "cross_drop_extensions",
    "termination_reason",
    "simulator_reason",
    "illegal",
    "post_top_drops",
    "base_reward",
    "shaping_sum",
    "discounted_shaping",
    "telescope_error",
    "min_margin",
    "initial_hash",
    "final_hash",
    "search_calls",
    "action_mean",
    "action_edge",
    "action_middle",
    *(prefix + k for prefix in ("drop_mean_", "time_mean_") for k in NAMES),
)


def records(run):
    m = run["meta"]
    for mode, games in run["data"].items():
        for g in games:
            stage = g["stage"]
            row = dict(
                job=m["job"], tag=run["tag"], train_seed=m["train_seed"], mode=mode
            )
            row.update(subset(g, FIELDS))
            for name, values in (("drop", g["raw_at"]), ("tick", g["fixed_ticks"])):
                for h in sorted(values, key=int):
                    row[f"score_at_{h}_{name}"] = values[h]
            for where in ("large", "corner"):
                pos = g[f"first_{where}_position"]
                for i, axis in enumerate("xy"):
                    row[f"first_{where}_{axis}"] = pos[i] if pos is not None else None
            row["latency_p95_ms"] = (
                float(np.quantile(g["latency_ms"], 0.95)) if g["latency_ms"] else None
            )
            row.update(
                subset(
                    stage,
                    ("total_mass", "first_cycle_mass", "live_mass", "live_through"),
                )
            )
            for flag in ("ready", "eligible", "held"):
                row.update({key + "_" + flag: stage[flag].get(key) for key in TARGETS})
            yield row


def check_selection(label, result):
    if (result["panel"], result["replicate"]) != LABELS[label]:
        raise ValueError("unexpected panel or stage")
    models = result["models"]
    ids = {(q["tag"], q["train_seed"]) for q in models}
    if len(ids) != len(models) or len({m["actor"] for m in models}) != len(ids):
        raise ValueError("duplicate policy")
    if label == "locked":
        expected = read(FOLDER / "frozen_tests.json")["models"]
        if {(q["parent"], q["actor"]) for q in models} != {
            (p["job"], p.get("state_sha256", p["sha256"])) for p in expected
        }:
            raise ValueError("incomplete locked panel")
    elif label == "sensor":
        seed = ANALYSIS["long"]["train_seeds"][0]
        if (
            len(ids) != 2
            or ("d3", seed) not in ids
            or any(s != seed for _, s in ids)
            or len(result["arms"]) != 2 * len(SENSORS)
        ):
            raise ValueError("expected all sensor ablations for a matched pair")
    else:
        phase = str(result["replicate"] + 1)
        required = {
            (a, s)
            for s in ANALYSIS["long"]["train_seeds"]
            for a in ["s0", *(arm + phase for arm in CORE)]
        }
        if not required <= ids:
            raise ValueError("missing core models")
        if label == "fresh-spatial":
            if (
                not {f"{b}-b1-3" for b in ANALYSIS["spatial"]["candidates"]}
                <= result["pairs"].keys()
            ):
                raise ValueError("missing primary spatial pairs")
        elif ids != required:
            raise ValueError("unexpected extra model")


def release(label, jobs, folder, out, confirmations=()):
    check_ids(jobs)
    if confirmations and label not in ("fresh-p3", "fresh-p4"):
        raise ValueError("confirmations only belong to stage gates")
    panels = [read_panel(folder / j) for j in jobs]
    result = analyze(panels)
    check_selection(label, result)
    gate = None
    if label in ("fresh-p3", "fresh-p4"):
        gate = campaign(folder, result["replicate"] + 1, jobs, confirmations)
        if any(gate[k] != result[k] for k in ("models", "protocol", "analysis")):
            raise ValueError("gate and panel disagree")
    rows = [r for p in panels for r in records(p)]
    n = PROTOCOL["panel_games"][result["panel"]]
    if len(rows) != n * len(jobs) * (len(SENSORS) if label == "sensor" else 1):
        raise ValueError("unexpected observations")
    path = out / f"{label}-games.csv"
    export(path, table(tuple(rows[0]), rows))
    result.update(games_sha256=digest(path), games=len(rows))
    if gate:
        gate_path = out / f"{label}-gate.json"
        export(gate_path, gate)
        result["gate_sha256"] = digest(gate_path)
    export(out / f"{label}.json", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("label", choices=LABELS)
    cli.add_argument("jobs", nargs="+")
    cli.add_argument("--confirmations", nargs="*", default=[])
    cli.add_argument("--folder", type=Path, default=Path("runtime/spatial/campaign"))
    cli.add_argument("--out", type=Path, default=Path("../docs/research/v01"))
    a = cli.parse_args()
    release(a.label, a.jobs, a.folder, a.out, a.confirmations)
