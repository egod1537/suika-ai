"""Retrospective material exposure from sealed search and neural games.

Use only the observed number of releases to replay an arm-independent token
prefix. No game, model, trajectory or action choice can use these labels.
"""

import argparse
import base64
import csv
import hashlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np

from experiment_runtime.studies import CLASSIC
from perception.data.schemas import digest
from planning.long_horizon.public_records import export, table
from planning.long_horizon.statistics import paired
from planning.long_horizon.training_exposure import prefixes
from planning.spatial.selected import PROFILE as STUDY
from planning.spatial.stages import LIMITS

from .design import PUBLIC, allocation, plan, read
from .release_fit import rows
from .report import PAIRS, TEACHERS
from .report import validate as validate_grid

MAC_MODES = (
    "3:w1",
    "w1",
    "budget-pp",
    "budget-pi",
    "budget-ip",
    "budget-ii",
    "short34",
    "third64",
    "adjacent",
    "react64",
)
MAC_PAIRS = (
    ("short34", "third64"),
    ("w1", "budget-pp"),
    ("budget-pp", "third64"),
    ("budget-pp", "react64"),
    ("3:w1", "adjacent"),
    ("budget-pp", "budget-ii"),
)
LABELS = ("W", "WM", "WW")
OUTCOMES = (
    "score",
    "drops",
    "watermelon",
    "clears",
    "before_W",
    "after_W",
    "after_WM",
    "after_WW",
    "W_live",
    "WM_live",
    "WW_live",
)


def archive(path):
    """Use the Mac handoff archive without extracting files to disk."""
    if read(STUDY) != (read(CLASSIC) | {"action_bins": 64, "max_episode_turns": 2000}):
        raise ValueError("study profile differs from 64-position Classic")
    with tarfile.open(path, "r:gz") as tar:
        members = tar.getmembers()
        if len(members) != len({m.name for m in members}):
            raise ValueError("duplicate member")

        def payload(name):
            f = tar.getmember("verified/" + name)
            if not f.isfile() or f.size > 20_000_000:
                raise ValueError("invalid archive record")
            return tar.extractfile(f).read()

        manifest = json.loads(payload("checksums.json"))

        def verified(name):
            raw = payload(name)
            if hashlib.sha256(raw).hexdigest() != manifest[name]:
                raise ValueError("incorrect member digest")
            return raw.decode("utf8")

        provenance = json.loads(verified("policy-verified.json"))
        if sorted(q["seed"] for q in provenance) != list(range(895200, 895328)) or any(
            not q["verified"]
            or q["reused"]
            or q["panel"] != "policy"
            or len(q["origin"]) != 10
            or set(q["origin"]) - {"native", "native_test"}
            for q in provenance
        ):
            raise ValueError("missing native policy records")
        data = []
        for file, tags in (
            ("budget.csv", MAC_MODES[:6]),
            ("follow.csv", MAC_MODES[6:]),
        ):
            for q in csv.DictReader(io.StringIO(verified(file))):
                m = q["mode"]
                n = int(q["turns"])
                c = int(q["checks"])
                actions = base64.b64decode(q["actions_b64"], validate=True)
                births = [int(s) for s in q["birth"].split()]
                clears = [int(s) for s in q["clear"].split()]
                if (
                    m not in tags
                    or q["end"] != "danger_line"
                    or int(q["delay"]) != 28
                    or not 1 <= n == len(actions) <= 2000
                    or max(actions) >= 64
                    or c < n
                    or any(t < 1 or t > n for t in births + clears)
                    or m == "w1"
                    and c != 64 * n
                    or m in ("third64", "short34")
                    and c > (64 if m == "third64" else 34) * n
                    or m.startswith("budget-")
                    and (not 16 * n <= c <= 64 * n or (c - 16 * n) % 12)
                ):
                    raise ValueError("unverified policy trace")
                data.append(
                    {
                        "seed": int(q["seed"]),
                        "tag": m,
                        "parent": 0,
                        "drops": n,
                        "score": int(q["score"]),
                        "watermelon": int(bool(births)),
                        "clears": len(clears),
                        "calls": c,
                    }
                )
    return data


def from_grid():
    path = PUBLIC / "grid41-test.csv"
    if read(path.with_suffix(".json"))["rows_sha256"] != digest(path):
        raise ValueError("changed 41-bin report")
    data = rows(path)
    validate_grid(data)
    if any(int(q["censored"]) for q in data):
        raise ValueError("require complete natural trajectories")
    return data


def extend(data, executable):
    result = []
    for q, (total, before, *times) in zip(
        data, prefixes(executable, data), strict=True
    ):
        row = {
            k: int(q[k])
            for k in (
                "seed",
                "parent",
                "score",
                "drops",
                "watermelon",
                "clears",
                "calls",
            )
        }
        row.update(tag=q["tag"], live_mass=before, total_mass=total)
        if "live_mass" in q and not row["clears"] and int(q["live_mass"]) != before:
            raise ValueError("material mismatch")
        for k, t in zip(LABELS, times, strict=True):
            row[k + "_drop"] = t
            row[k + "_live"] = int(0 < t < row["drops"])
            if k + "_live" in q and int(q[k + "_live"]) != row[k + "_live"]:
                raise ValueError("different exposure")
        result.append(row)
    return result


def group(rows_, source):
    if source == "policy":
        seeds = list(range(895200, 895328))
        parents = {k: [0] for k in MAC_MODES}
    elif source == "grid41":
        seeds = allocation()["test"]
        parents = {
            k: ([0] if k in TEACHERS else [r["s"] for r in plan()["init"]])
            for pair in PAIRS
            for k in pair
        }
    else:
        raise ValueError("unknown source")
    expected = {(s, tag, p) for s in seeds for tag, run in parents.items() for p in run}
    data = {}
    shared = {}
    for r in rows_:
        key = (int(r["seed"]), r["tag"], int(r["parent"]))
        if key not in expected or key in data:
            raise ValueError("unexpected seed or duplicate")
        q = {k: int(v) for k, v in r.items() if k != "tag"}
        n = q["drops"]
        if (
            not 1 <= n <= 200000
            or not n <= q["total_mass"] <= 16 * n
            or q["total_mass"] - q["live_mass"] not in (1, 2, 4, 8, 16)
            or q["watermelon"] not in (0, 1)
            or min(q["score"], q["calls"], q["clears"]) < 0
            or q["watermelon"]
            and q["total_mass"] < LIMITS["W"]
            or q["clears"]
            and (not q["watermelon"] or q["total_mass"] < LIMITS["WW"])
        ):
            raise ValueError("invalid game")
        last = 0
        for k in LABELS:
            t = q[k + "_drop"]
            if (
                not 0 <= t <= n
                or bool(t) != (q["total_mass"] >= LIMITS[k])
                or q[k + "_live"] != int(0 < t < n)
                or (0 < t < n) != (q["live_mass"] >= LIMITS[k])
                or t
                and (t <= last or shared.setdefault((q["seed"], k), t) != t)
            ):
                raise ValueError("inconsistent material prefix")
            q["after_" + k] = n - t if t else 0
            last = t
        q["before_W"] = n - q["after_W"]
        data[key] = q
    if data.keys() != expected:
        raise ValueError("incomplete matched panel")
    for (s, _, _), q in data.items():
        if any(
            not q[k + "_drop"] and shared.get((s, k), q["drops"] + 1) <= q["drops"]
            for k in LABELS
        ):
            raise ValueError("unreported crossing")
    return {
        k: {
            m: np.array([[data[s, k, p][m] for s in seeds] for p in run])
            for m in (*OUTCOMES, "calls")
        }
        for k, run in parents.items()
    }


def summarize(data, source):
    blocks = group(data, source)
    means = {}
    for tag, m in blocks.items():
        means[tag] = {key: float(v.mean()) for key, v in m.items()} | {
            "games": int(m["score"].size),
            "calls_per_drop": float(m["calls"].sum() / m["drops"].sum()),
        }

    def estimate(a, b):
        measures = {}
        for key in OUTCOMES:
            d = paired(a[key], b[key])
            measures[key] = {k: d[k] for k in ("delta", "ci", "wins", "ties")}
        return measures

    effects = {
        b + "-" + a: estimate(blocks[a], blocks[b])
        for a, b in (MAC_PAIRS if source == "policy" else PAIRS)
    }
    if source == "policy":

        def average(left, right):
            return {
                k: (blocks["budget-" + left][k] + blocks["budget-" + right][k]) / 2
                for k in OUTCOMES
            }

        effects["interval_root"] = estimate(average("pp", "pi"), average("ip", "ii"))
        effects["interval_next"] = estimate(average("pp", "ip"), average("pi", "ii"))
    return {"arms": means, "effects": effects}


def publish(executable, archive_path=None):
    source = "policy" if archive_path is not None else "grid41"
    data = archive(archive_path) if archive_path is not None else from_grid()
    data = extend(data, executable)
    main = summarize(data, source)
    path = PUBLIC / ("depth-" + source + ".csv")
    export(path, table(tuple(data[0]), data))
    if summarize(rows(path), source) != main:
        raise ValueError("altered exposure table")
    export(
        path.with_suffix(".json"),
        main
        | {
            "rows_sha256": digest(path),
            "source": digest(archive_path or PUBLIC / "grid41-test.csv"),
            "scope": "Retrospective. Observed releases, including zero further drops if the threshold was never reached. Marginal effects use paired per-seed arm averages. Nominal 95% crossed bootstrap intervals, 10000 draws. No unsupported noninferiority or policy selection.",
        },
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("executable", type=Path)
    ap.add_argument("--archive", type=Path)
    options = ap.parse_args()
    publish(options.executable, options.archive)
