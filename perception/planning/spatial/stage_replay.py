"""Verified retrospective stage analysis for fixed/drop-with-waits Classic traces."""

import argparse
import base64
import csv
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import psutil

from experiment_runtime.contracts import digest_obj
from experiment_runtime.studies import CLASSIC
from perception.data.schemas import digest, write_json
from planning.fruit_ledger import current_type
from planning.long_horizon.statistics import paired
from planning.state import public_board

from .futures import new_world
from .motion import MODES, REFERENCE, act, key
from .selected import PROFILE, case
from .stages import LIMITS, StageLedger, summarize, wm_geometry
from .supports import Supports, disks, layout, support_summary


def replay(env, p, game, *, hold=16, waits=None, save=True, trace_drops=False):
    """Validate a whole trace on the original platform. Capture only live entry boards."""
    actions = game["actions"]
    n = len(actions)
    if n != game.get("drops", n) or not n or (waits is not None and len(waits) != n):
        raise ValueError("incomplete history")
    ob, _ = env.reset(game["seed"])
    ledger = StageLedger()
    intervals = []
    wait_score = wait_merges = 0
    path = CLASSIC if p.actions == 512 else PROFILE
    if p.actions not in (64, 512) or p.config_hash != digest(path):
        raise ValueError("unidentified Classic geometry")
    supports = Supports(p, path)
    if trace_drops:
        from .drop_ancestry import DropAudit

        audit = DropAudit(env, p, path)
    tokens, scores, entries, durations = [], [], [], []
    for i, a in enumerate(actions):
        if (
            env.is_finished()
            or not env.can_drop()
            or type(a) is not int
            or not 0 <= a < p.actions
            or not ob["action_mask"][a]
        ):
            raise ValueError("illegal replay action")
        token = current_type(ob, p)
        tokens.append(token)
        parts = [dict(drop_bin=a, hold_ticks=hold)]
        if hold == 55 and waits is None:
            # The archived +55 rule observes +16, +28, +40 and +55, stopping
            # on a terminal interval. One API call accepts at most 50 ticks.
            parts = [dict(drop_bin=a, hold_ticks=16)]
            parts.extend(dict(wait_ticks=w) for w in (12, 12, 15))
        elif waits is not None:
            parts.extend(dict(wait_ticks=w) for w in waits[i])
        events = []
        elapsed = 0
        for command in parts:
            if env.is_finished():
                if hold == 55 and waits is None:
                    break
                raise ValueError("wait after termination")
            ob, gain, term, trunc, info = act(env, **command)
            intervals.append(info["physics_ticks"])
            if "wait_ticks" in command:
                wait_score += gain
                wait_merges += len(info["merge_events"])
            elapsed += info["physics_ticks"]
            events.extend(info["merge_events"])
        live = env.can_drop() and not env.is_finished()
        if info["turn"] != i + 1 or live != (not term and not trunc):
            raise ValueError("incomplete decision interval")
        durations.append(elapsed)
        scores.append(info["score"])
        kinds = ob["objects"][ob["object_mask"], 4:].argmax(1)
        if trace_drops:
            audit.record(env, token, a, events, info["score"] - ledger.points, term)
        starts = ledger.step(
            token, events, live=live, observed=np.bincount(kinds, minlength=11)
        )
        if ledger.points != env.score:
            raise ValueError("event/score drift")
        supports.observe(env, events, i + 1, live)
        if starts and save:
            record = dict(
                drop=i + 1,
                starts=starts,
                board=public_board(ob, p),
                score=ledger.points,
                ticks=info["total_physics_ticks"],
                prefix_hash=digest_obj(
                    [
                        actions[: i + 1],
                        hold,
                        waits[: i + 1] if waits is not None else None,
                    ]
                ),
            )
            objects = env.frame_state()["objects"]
            if "held/WM" in starts:
                record["wm"] = wm_geometry(objects, p)
            record["layout"] = layout(list(disks(objects, p, path)), p.width)[0]
            entries.append(record)
    row = ledger.finish(seed=game["seed"], score=game["score"], ended=term)
    if trace_drops:
        row["ancestry"] = audit.finish(row)
    row["supports"] = supports.finish(row)
    for k, v in dict(
        tokens=tokens,
        scores=scores,
        durations=durations,
        interval_ticks=intervals,
        wait_score=wait_score,
        merges_in_wait=wait_merges,
        ticks=info["total_physics_ticks"],
        merges=len(ledger.seen),
        end=info["termination_reason"],
        simulator_reason=info["termination_reason"],
        terminal=term,
        birth=row["births"],
        clear=row["clears"],
        top=bool(row["births"]),
        top_tier=bool(row["births"]),
        watermelon=bool(row["births"]),
        number_removed=len(row["clears"]),
        clears=len(row["clears"]),
    ).items():
        if k in game and game[k] != v:
            raise ValueError("changed replay field " + k)
    if (
        "termination_reason" in game
        and (game["termination_reason"] == "gameover") != term
    ):
        raise ValueError("physical termination changed")
    if "inventory" in game:
        inventory = game["inventory"]
        if (
            inventory["dropped_units"] != row["total_mass"]
            or inventory["final_counts"] != ledger.counts
            or inventory["drop_counts"] != [tokens.count(i) for i in range(5)]
        ):
            raise ValueError("stored inventory changed")
    return dict(row=row, entries=entries, tokens=tokens, scores=scores)


def split_scores(games1, games2):
    """Paired decomposition at the last jointly live decision. Descriptive."""
    if set(games1) != set(games2) or not games1:
        raise ValueError("unmatched survival comparison")
    obs = defaultdict(list)
    for seed, a in sorted(games1.items()):
        b = games2[seed]
        k = min(a["row"]["live_through"], b["row"]["live_through"])
        if a["tokens"][:k] != b["tokens"][:k] or not all(
            r["row"]["gameover"] and r["row"]["seed"] == seed for r in (a, b)
        ):
            raise ValueError("censored or unmatched pair")
        for r in (a, b):
            common = r["scores"][k - 1] if k else 0
            obs["common"].append(common)
            obs["tail"].append(r["scores"][-1] - common)
            obs["final"].append(r["scores"][-1])
            obs["drops"].append(r["row"]["drops"])
            obs["live_after_200"].append(r["row"]["live_through"] >= 200)
    return {
        k: dict(left=sum(v[::2]), right=sum(v[1::2]), **paired(v[::2], v[1::2]))
        for k, v in obs.items()
    }


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        output = {}
        for row in csv.DictReader(stream):
            name = (key(row), int(row["seed"]))
            if name in output:
                raise ValueError("duplicate archived trial")
            output[name] = row
    return output


def read(path):
    return json.loads(path.read_bytes())


def save_report(folder, label, groups, source, **other):
    summary = {k: summarize([q["row"] for q in v.values()]) for k, v in groups.items()}
    pooled = summarize([q["row"] for v in groups.values() for q in v.values()])
    rows = [
        dict(arm=k, **q["row"], entries=q["entries"])
        for k, v in groups.items()
        for q in v.values()
    ]
    if any("ancestry" in row for row in rows):
        from .drop_ancestry import summarize as summarize_ancestry

        other["ancestry"] = {
            k: summarize_ancestry([r["row"] for r in group.values()])
            for k, group in groups.items()
        }
    write_json(folder / f"stage-{label}-rows.json", rows)
    write_json(
        folder / f"stage-{label}.json",
        dict(
            by_arm=summary,
            pooled=pooled,
            source=source,
            supports=support_summary([s for q in rows for s in q["supports"]]),
            **other,
        ),
    )
    print(
        label,
        pooled["games"],
        pooled["birth_games"],
        pooled["max_mass"],
        pooled["stages"],
        flush=True,
    )


def verify_supports(groups, path):
    if not path.exists():
        return None
    measured = {
        (k, s, q["level"]): q
        for k, games in groups.items()
        for s, r in games.items()
        for q in r["row"]["supports"]
    }
    total = len(measured)
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            name = (key(r), int(r["seed"]), int(r["level"]))
            actual = measured.pop(name)
            for field, val in actual.items():
                if field == "area":
                    continue
                required = float(r[field]) if r[field] else None
                v = round(val, 5) if field in ("floor", "wall") else val
                if required != v:
                    raise ValueError(
                        f"support mismatch {name} {field}: {v} vs {required}"
                    )
    if measured:
        raise ValueError("missing support rows")
    return dict(sha256=digest(path), rows=total)


def corner(folder, source):
    env, p, _ = case()
    one, two = "w1/7/28", "triple-edge/7/28"
    table = csv_rows(source)
    groups = defaultdict(dict)
    if len(table) != 256:
        raise ValueError("incomplete paired corner diagnostic")
    for s in range(126000, 126128):
        for name in (one, two):
            r = table[name, s]
            game = dict(
                seed=s,
                score=int(r["score"]),
                end=r["end"],
                drops=int(r["turns"]),
                actions=list(base64.b64decode(r["actions_b64"], validate=True)),
                birth=list(map(int, r["birth"].split())),
                clear=list(map(int, r["clear"].split())),
            )
            groups[name][s] = replay(env, p, game, hold=28)
        if (s + 1) % 16 == 0:
            print("corner pairs", s - 125999, flush=True)
    save_report(
        folder,
        "corner",
        groups,
        dict(profile=p.config_hash, csv=digest(source), usage="exploratory"),
        comparison=split_scores(groups[one], groups[two]),
    )


def archived(folder, source):
    env, p, example = case()
    target = source.with_name("milestones.csv")
    expected = csv_rows(target)
    games = csv_rows(source)
    study = read(folder / "study03.json")["spec"]
    if (
        study["csv"] != digest(source)
        or study["profile"] != p.config_hash
        or len(games) != 1536
        or set(games) != set(expected)
    ):
        raise ValueError("inconsistent archived panels")
    groups = defaultdict(dict)
    archive = folder / ("study03-" + study["code"][:12])
    if not archive.exists():
        archive = folder / "study03"
    for seed in range(1000, 1128):
        ref = read(archive / f"{seed}.json")
        if (
            ref["contract"] != digest_obj(study)
            or [r["arm"] for r in ref["rows"]] != study["arms"]
        ):
            raise ValueError("archived replay signature changed")
        for baseline in ref["rows"]:
            arm = baseline["arm"]
            s = games[arm, seed]
            row = expected[arm, seed]
            if baseline["seed"] != seed or s["end"] != "danger_line" or s["clear"]:
                raise ValueError("different archive")
            actions = list(base64.b64decode(s["actions_b64"], validate=True))
            q = replay(
                env,
                p,
                dict(baseline, actions=actions, end=s["end"]),
                hold=int(s["delay"]),
            )
            data = q["row"]
            if (
                data["held"] != {k: int(row[k]) for k in LIMITS if row[k]}
                or any(
                    int(row[k]) != data[k] for k in ("live_mass", "total_mass", "score")
                )
                or int(row["turns"]) != data["drops"]
                or data["ready"].get("W")
                != (int(row["ready"]) if row["ready"] else None)
                or list(map(int, row["birth"].split())) != data["births"]
            ):
                raise ValueError(f"milestones disagree for {arm} seed {seed}")
            groups[arm][seed] = q
        if (seed + 1) % 8 == 0:
            print("verified", (seed - 999) * 12, len(games), flush=True)
    a, b = REFERENCE[:2]
    counts = {
        name: sum(int(r[name]) for (arm, _), r in games.items() if arm == b)
        for name in ("changed", "firstdeath", "turns")
    }
    save_report(
        folder,
        "study",
        groups,
        dict(
            profile=p.config_hash,
            csv=digest(source),
            milestones=digest(target),
            foundations=verify_supports(groups, source.with_name("foundations.csv")),
        ),
        comparison=split_scores(groups[a], groups[b]),
        recorded=counts,
    )
    q = replay(env, p, example, hold=example["delay"])
    save_report(
        folder,
        "selected",
        {"selected": {example["seed"]: q}},
        dict(profile=p.config_hash, usage="selected-training-only"),
    )


def local(folder, which, n):
    env, p = new_world()
    groups = defaultdict(dict)
    if which == "motion":
        files = [folder / "motion-v2" / f"{i:03}.json" for i in range(n)]
        sig = read(folder / f"motion-probe-{n}.json")["contract"]
        for index, f in enumerate(files):
            batch = read(f)
            if batch["contract"] != sig or [r["mode"] for r in batch["games"]] != list(
                MODES
            ):
                raise ValueError("new timing protocol")
            for r in batch["games"]:
                trace = r["trace"]
                rec = dict(
                    r,
                    actions=[t["action"] for t in trace],
                    tokens=[t["token"] for t in trace],
                    scores=[t["score"] for t in trace],
                )
                q = replay(
                    env,
                    p,
                    rec,
                    waits=[[w[2] for w in t["waits"]] for t in trace],
                    trace_drops=True,
                )
                groups[r["mode"]][r["seed"]] = q
            if (index + 1) % 8 == 0:
                print("verified", index + 1, n, flush=True)
    else:
        from .compare_next import ALL, setup, verify_game
        from .compare_search import check

        sig, old = setup(folder)
        for arm in (*ALL, "m0", "m1", "ppo", "random"):
            for i in range(n if arm not in ("m0", "m1") else n // 2):
                r = (
                    verify_game(folder, arm, i, sig, old)
                    if arm in ALL
                    else check(folder, arm, i, old["spec"], old["signature"])
                )
                groups[arm][r["seed"]] = replay(env, p, r, trace_drops=True)
    comparisons = {}
    a = "fixed16" if which == "motion" else "g0"
    for k, v in groups.items():
        if len(v) != n and k not in ("m0", "m1"):
            raise ValueError("incomplete replay")
        if k != a and all(
            x["row"]["gameover"] for g in (groups[a], v) for x in g.values()
        ):
            comparisons[k] = split_scores({s: groups[a][s] for s in v}, v)
    save_report(
        folder,
        which,
        groups,
        dict(profile=p.config_hash, contract=sig),
        comparison=comparisons,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source", choices=["archive", "motion", "search", "corner"])
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    ap.add_argument("--csv", type=Path)
    ap.add_argument("--count", type=int)
    args = ap.parse_args()
    if os.name == "nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    if args.source == "archive":
        archived(args.folder, args.csv)
    elif args.source == "corner":
        corner(args.folder, args.csv.with_name("corner.csv"))
    else:
        local(
            args.folder,
            args.source,
            args.count or (128 if args.source == "motion" else 8),
        )
