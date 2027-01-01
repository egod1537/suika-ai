"""Audit the published 840 public observations and 128 overlapping NEXT children."""

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from planning.spatial.density_diagnostic import TAGS

PUBLIC = Path(__file__).resolve().parents[3] / "docs/research/v01"


def test_all_coverage_and_survival_denominators():
    d = json.loads((PUBLIC / "density.json").read_bytes())
    with (PUBLIC / "density.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    s = d["summary"]
    assert len(set(q["index"] for q in rows)) == len(rows) == s["n"] == 840
    counts = Counter(q["episode"] for q in rows)
    assert len(counts) == s["episodes"] == 210
    assert Counter(counts.values()) == {2: 1, 4: 208, 6: 1}
    assert d["scenes_per_episode"] == {
        str(k): v for k, v in Counter(counts.values()).items()
    }
    assert sum(int(r["changes"]) for r in rows) == s["changes"] == 10
    for tag in TAGS:
        results = s["summary"][tag]
        c = results["coverage"]
        for field in (
            "available",
            "higher_when_absent",
            "intervals",
            "miss_same",
            "miss_higher_when_absent",
            "missed",
            "missed_any",
        ):
            key = field if field in rows[0] else f"{tag}_{field}"
            assert sum(int(r[key]) for r in rows) == c[field]
        for k in ("live", "max_gain"):
            rec = results["difference_from_reserve"]["available" if k == "live" else k]
            delta = []
            for r in rows:
                a, b = r[f"reserve_{k}"], r[f"{tag}_{k}"]
                if k == "live":
                    delta.append(int(int(b) > 0) - int(int(a) > 0))
                elif a and b:
                    delta.append(int(b) - int(a))
            assert len(delta) == rec["n"] and abs(np.mean(delta) - rec["mean"]) < 1e-10
            assert (
                sum(v > 0 for v in delta) == rec["better"]
                and sum(v < 0 for v in delta) == rec["worse"]
            )


def test_two_drop_discovery_only_matches_checked_children():
    data = json.loads((PUBLIC / "density.json").read_bytes())
    dense = json.loads((PUBLIC / "study-next.json").read_bytes())["dense"]
    best = {
        (r["board"], r["first"]): r["methods"]["orig"]["best"] for r in dense["rows"]
    }
    assert len(best) == data["verified_children"] == 128
    assert data["summary"]["next_calls"] == 12 * len(best)
    assert len(data["changed"]) == data["summary"]["changed_roots"] == 9
    for r in data["changed"]:
        choices = set(map(int, r["first"]))
        for name, drop in (("reserve", "added"), ("bracket", "removed")):
            actions = choices - set(r[drop])
            assert len(actions) == 16
            scores = [best.get((r["index"], a)) for a in actions]
            assert (
                max((v for v in scores if v is not None), default=None)
                == r["two"][name]
            )
        for a, v in r["first"].items():
            assert (v is not None) == ((r["index"], int(a)) in best)
    assert [
        r["index"]
        for r in data["changed"]
        if r["two"]["reserve"] != r["two"]["bracket"]
    ] == [430]
