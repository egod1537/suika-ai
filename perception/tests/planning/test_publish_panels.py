"""Check evaluation releases against the game table and immutable last checkpoint."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

import pytest

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest
from planning.long_horizon.freeze import ANALYSIS, FOLDER, PROTOCOL
from planning.long_horizon.panel_data import SENSORS
from planning.long_horizon.protocol import panel
from planning.long_horizon.publish_panels import check_selection

OUT = Path(__file__).resolve().parents[3] / "docs/research/v01"


def load(name):
    return json.loads((OUT / (name + ".json")).read_bytes())


def inspect_release(name):
    report = load(name)
    check_selection(name, report)
    assert report["protocol"] == digest_obj(PROTOCOL)
    assert report["analysis"] == digest_obj(ANALYSIS)
    seeds = panel(PROTOCOL, report["panel"], replicate=report["replicate"])
    assert digest_obj(seeds) == report["environment"]
    modes = SENSORS if name == "sensor" else ("clean",)
    index = {m["job"]: (m["tag"], m["train_seed"]) for m in report["models"]}
    game_path = OUT / (name + "-games.csv")
    assert digest(game_path) == report["games_sha256"]
    checked = defaultdict(list)
    roots = defaultdict(set)
    scores = defaultdict(list)
    with game_path.open(encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            job, mode, s = r["job"], r["mode"], int(r["seed"])
            assert index[job] == (r["tag"], int(r["train_seed"]))
            assert int(r["episode"]) == len(checked[job, mode])
            checked[job, mode].append(s)
            roots[s].add(r["initial_hash"])
            tag = r["tag"] if mode == "clean" else r["tag"] + "/" + mode
            scores[tag].append(int(r["score"]))
            assert int(r["decisions"]) == int(r["drops"])
            assert int(r["waits"]) == int(r["search_calls"]) == int(r["illegal"]) == 0
    assert checked == {(job, mode): seeds for job in index for mode in modes}
    assert all(len(h) == 1 for h in roots.values())
    assert report["games"] == len(index) * len(seeds) * len(modes)
    for tag, values in scores.items():
        arm = report["arms"][tag]["overall"]
        assert arm["n"] == len(values)
        assert arm["mean"] == pytest.approx(fmean(values))
    if name in ("fresh-p3", "fresh-p4"):
        gate = load(name + "-gate")
        assert gate["models"] == report["models"]
        assert digest(OUT / (name + "-gate.json")) == report["gate_sha256"]
        phase = name[-1]
        for left, right in ANALYSIS["long"]["score_comparisons"]:
            a = left if left == "s0" else left + phase
            b = right + phase
            diff = report["pairs"][b + "-" + a]["effects"]["score"]
            assert diff["delta"] == pytest.approx(fmean(scores[b]) - fmean(scores[a]))
    return report


def test_stage_three_released_panel_and_review():
    report = inspect_release("fresh-p3")
    assert report["games"] == 750
    gate = load("fresh-p3-gate")
    assert Counter(q["state"] for q in gate["runs"]) == {
        "learning": 5,
        "plateau_uncertain": 7,
    }
    assert gate["recommendation"] == "paired_extension_if_budgeted"
    with pytest.raises(ValueError, match="stage"):
        check_selection("fresh-p4", report)
    report["models"].pop()
    with pytest.raises(ValueError, match="missing core"):
        check_selection("fresh-p3", report)


def test_continuation_is_last_p3_state_for_every_pair():
    pins = json.loads((FOLDER / "continuations.json").read_bytes())
    assert len(pins) == 12
    gate = load("fresh-p3-gate")
    assert not PROTOCOL["auto_extend"]
    expected = {(q["arm"], q["seed"], q["job"]) for q in gate["runs"]}
    assert {(p["arm"], p["seed"], p["job"]) for p in pins} == expected
    with (OUT / "training-checkpoints.csv").open(encoding="utf8", newline="") as f:
        last = {
            (r["arm"], int(r["train_seed"])): r["sha256"]
            for r in csv.DictReader(f)
            if int(r["epoch"]) == PROTOCOL["stage_epochs"][2]
        }
    for p in pins:
        assert p["sha256"] == last[p["arm"], p["seed"]]
