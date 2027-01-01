"""Audit the amount of material present at actual stochastic PPO decisions.

Only sealed, continuous fixed-drop segments with zero removals are supported.
A complete game belongs to the segment where it ended. Count each decision
once, even when a game continues from a previous truncated rollout.
"""

import argparse
import csv
import hashlib
import subprocess
from collections import Counter
from pathlib import Path

from experiment_runtime.studies import CLASSIC
from perception.data.schemas import digest
from planning.spatial.stages import LIMITS

from .curves import identity, read, read_lines
from .public_records import check_ids, export, table

STAGES = ("W", "WM", "WW")


def prefixes(executable, games):
    """Use the engine's own queue on recorded drops. No actions or future draws returned."""
    data = "".join(f"{i} {r['seed']} {r['drops']}\n" for i, r in enumerate(games))
    result = subprocess.run(
        [executable, CLASSIC],
        input=data,
        text=True,
        capture_output=True,
        check=True,
        timeout=60,
    )
    measurements = []
    for i, (game, row) in enumerate(
        zip(games, result.stdout.splitlines(), strict=True)
    ):
        index, mass, before, *turns = map(int, row.split())
        n = int(game["drops"])
        if (
            i != index
            or len(turns) != len(STAGES)
            or not 1 <= n <= 200000
            or not n <= mass <= 16 * n
            or mass - before not in {1, 2, 4, 8, 16}
        ):
            raise ValueError("wrong prefix")
        last = 0
        for t, k in zip(turns, STAGES, strict=True):
            if (
                not 0 <= t <= n
                or bool(t) != (mass >= LIMITS[k])
                or (0 < t < n) != (before >= LIMITS[k])
                or (t and t <= last)
            ):
                raise ValueError("wrong crossing")
            last = t
        measurements.append((mass, before, *turns))
    return measurements


def replay_check(executable, path):
    with path.open(encoding="utf8", newline="") as source:
        rows = list(csv.DictReader(source))
    if len(rows) != 6264:
        raise ValueError("expected the full P3 replay archive")
    names = ["total_mass", "live_mass", *(k + "_ready" for k in STAGES)]
    for row, m in zip(rows, prefixes(executable, rows), strict=True):
        if (
            row["gameover"] != "True"
            or int(row["clears"])
            or tuple(int(row[k] or 0) for k in names) != m
        ):
            raise ValueError("prefix disagrees with archived replay")
    return len(rows)


def load_job(folder, m):
    path = folder / m["job"]
    record, _ = identity(path)
    if (
        m["hashes"]["run-manifest"] != digest(path / "run_manifest.json")
        or m["environment_sha256"]
        != hashlib.sha256(CLASSIC.read_text(encoding="utf8").encode()).hexdigest()
    ):
        raise ValueError("different model or environment")
    files = {}
    for key, name in [
        ("cycles", "training-cycles.jsonl"),
        ("censored", "partial-cycles.json"),
    ]:
        sha = digest(path / name)
        if sha != record["files"][name] or sha != record["artifacts"][key]["sha256"]:
            raise ValueError("changed cycle records")
        files[key] = sha
    return (
        read_lines(path / "training-cycles.jsonl"),
        read(path / "partial-cycles.json"),
        files,
    )


def exposures(n, skip, turn):
    """Decisions k=skip+1 ... n have already seen k-1 fruit."""
    if not 0 <= skip < n or not 0 <= turn <= n:
        raise ValueError("invalid pre-drop accounting")
    return n - max(turn, skip) if turn else 0


def segment(m, complete, tails, measured, parent=None):
    c = m["run"]["counters"]
    d = m["design"]
    t = m["run"]["trainer"]
    slots = t["envs"]
    length = t["horizon"]
    begin, end = d["begin_epoch"], d["end_epoch"]
    if (
        c["total_waits"]
        or c["errors"]
        or c["total_removals"]
        or c["total_drops"] != slots * length * end
        or c["decisions"] != c["total_drops"]
        or m["run"]["env"]["hold_mode"] != "fixed_drop"
        or bool(begin) != (parent is not None)
    ):
        raise ValueError("require uninterrupted drop-only training without clears")
    if parent is not None:
        prev, unfinished, last_ids = parent
        if (
            m["run"]["initialization"]["previous"]["job"] != prev["job"]
            or m["seed"] != prev["seed"]
            or d["arm"] != prev["design"]["arm"]
            or prev["design"]["end_epoch"] != begin
        ):
            raise ValueError("wrong continuation")
        old = prev["run"]["counters"]
    else:
        old = Counter()
        unfinished = []
        last_ids = list(range(slots))
    pending = {r["slot"]: r for r in unfinished}
    ids = last_ids.copy()
    turns = [begin * length] * slots
    ended = set()
    stats = Counter()
    rolls = {k: set() for k in STAGES}
    for i, (r, values) in enumerate(zip(complete + tails, measured, strict=True)):
        done = i < len(complete)
        s = r["slot"]
        n = r["drops"]
        mass, before, *first = values
        if (
            s not in range(slots)
            or s in ended
            or r["episode_id"] != ids[s]
            or r["cycle_id"]
            or r["start_drop"]
            or n != r["end_drop"]
            or n != r["decisions"]
            or r["status"] != ("gameover" if done else "censored")
            or r["score_delta"] < 0
            or r["ticks"] < n
            or r["first_watermelon"] is not None
            and mass < LIMITS["W"]
        ):
            raise ValueError("invalid training episode")
        prior = pending.pop(s, None)
        skip = prior["drops"] if prior else 0
        if prior and (
            r["seed"] != prior["seed"]
            or r["score_delta"] < prior["score_delta"]
            or r["ticks"] <= prior["ticks"]
            or prior["first_watermelon"] is not None
            and r["first_watermelon"] != prior["first_watermelon"]
        ):
            raise ValueError("different saved game at continuation")
        turns[s] += n - skip
        version = (turns[s] - 1) // length
        if r["model_version"] != version or r["policy_version"] != version:
            raise ValueError("policy version does not match slot history")
        for key, turn in zip(STAGES, first, strict=True):
            seen = exposures(n, skip, turn)
            stats[key + "_decisions"] += seen
            stats[key + "_ready"] += int(done and turn > 0)
            stats[key + "_live"] += int(done and 0 < turn < n)
            if seen:
                rolls[key].update(range((turns[s] - seen) // length, version + 1))
        stats["max_seen"] = max(stats["max_seen"], before)
        stats["max_including_tails"] = max(stats["max_including_tails"], mass)
        stats["actions"] += n - skip
        stats["ticks"] += r["ticks"] - (prior["ticks"] if prior else 0)
        if done:
            ids[s] += slots
            stats["birth_games"] += int(r["first_watermelon"] is not None)
            # Upper bound only. First birth may occur later or on a losing drop.
            stats["WM_live_with_birth_in_game"] += int(
                r["first_watermelon"] is not None and before >= LIMITS["WM"]
            )
            stats["completed_score"] += r["score_delta"]
            stats["max_final_mass"] = max(stats["max_final_mass"], mass)
            stats["max_mass_before_loss"] = max(stats["max_mass_before_loss"], before)
        else:
            ended.add(s)
    if (
        pending
        or set(turns) != {end * length}
        or len(complete) != c["total_episodes"] - old["total_episodes"]
        or any(
            stats[key] != c[field] - old[field]
            for key, field in [
                ("birth_games", "top_tier_games"),
                ("completed_score", "total_completed_score"),
                ("ticks", "total_ticks"),
                ("actions", "total_drops"),
            ]
        )
    ):
        raise ValueError("training counters disagree")
    return dict(
        job=m["job"],
        stage=d["stage"],
        arm=d["arm"],
        train_seed=m["seed"],
        completed=len(complete),
        carry_in=len(unfinished),
        carry_out=len(tails),
        rollouts=end - begin,
        **{k + "_rollouts": len(v) for k, v in rolls.items()},
        **stats,
    ), ids


def publish(executable, folder, out):
    source = out / "training-runs.json"
    archive = out / "stages-core.csv"
    verified = replay_check(executable, archive)
    models = read(source)["models"]
    check_ids([m["job"] for m in models])
    parents = {}
    records = {}
    rows = []
    for m in sorted(models, key=lambda m: m["design"]["stage"]):
        complete, tails, files = load_job(folder, m)
        prev = m["run"]["initialization"].get("previous", {}).get("job")
        measured = prefixes(executable, complete + tails)
        row, ids = segment(m, complete, tails, measured, parents.get(prev))
        rows.append(row)
        records[m["job"]] = files
        parents[m["job"]] = (m, tails, ids)
    dest = out / "training-exposure.csv"
    export(dest, table(tuple(rows[0]), rows))
    export(
        dest.with_suffix(".json"),
        {
            "training_sha256": digest(source),
            "rows_sha256": digest(dest),
            "replay_sha256": digest(archive),
            "replay_checks": verified,
            "thresholds": {k: LIMITS[k] for k in STAGES},
            "inputs": records,
            "method": "Actual decisions grouped by segment and pre-drop inventory. Completed games grouped at termination. Carry-in prefixes counted in the original training segment. No removals, no future drops and no policy input.",
        },
    )
    print(
        "verified replays",
        verified,
        "segments",
        len(rows),
        "decisions",
        sum(r["actions"] for r in rows),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--folder", type=Path, default=Path("runtime/spatial/campaign"))
    parser.add_argument("--out", type=Path, default=Path("../docs/research/v01"))
    args = parser.parse_args()
    publish(args.executable.resolve(strict=True), args.folder, args.out)
