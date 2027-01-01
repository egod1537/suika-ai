"""Three selected variable-timing rescues. No changes to the fixed PPO or its search.

Only the last incoming x is varied on the fine grid. The first move, its
original 64-bin coordinate and every earlier decision are kept exactly.
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest, write_json
from planning.long_horizon.public_records import export

from .futures import new_world
from .moving_case import observe
from .selected import PROFILE, desktop
from .stage_replay import csv_rows
from .terminal_audit import WAITS, read_records
from .terminal_pairs import prefix

CASES = {
    1049: (169, 17, (17, 18, 19)),
    1019: (212, 49, range(14, 21)),
    1015: (223, 53, (62, 63)),
}


def reference(path):
    """Extract only the pinned selected blocks, even if the full study is still growing."""
    records = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for line in csv.DictReader(f):
            if line["seed"] not in {str(k) for k in CASES}:
                continue
            q = {k: int(v) for k, v in line.items()}
            key = (q["seed"], q["first_wait"], q["b"])
            if key in records or q["a"] != CASES[key[0]][1]:
                raise ValueError("changed or duplicate first action")
            records[key] = q
    expected = {
        (s, w, b)
        for s in CASES
        for w in ((0,) if s == 1049 else (0, 16))
        for b in range(64)
    }
    if set(records) != expected:
        raise ValueError("incomplete selected paths")
    return records


def trace(root, p, grid, b):
    if not root.can_drop() or root.is_finished():
        raise ValueError("unavailable NEXT")
    n = grid.schema()["actions"]
    a = round(b * (p.actions - 1) / (n - 1))
    x = grid.action_position(b)
    child = root.clone()
    stamp = root.last_result()[-1]["total_physics_ticks"]
    child.begin_desktop_decision_at_position(a, x)
    while not child.is_finished() and not child.can_drop():
        child.tick()
    release = (
        child.last_result()[-1]["total_physics_ticks"] - stamp
        if not child.is_finished()
        else None
    )
    row = dict(bin=b, x=x, release=release)
    previous = 0
    for t in WAITS:
        for _ in range(t - previous):
            if child.is_finished():
                break
            child.tick()
        previous = t
        info = child.last_result()[-1]
        merges = info["merge_events"]
        if (
            info["error"]
            or child.is_truncated()
            or child.score != root.score + sum(q["points"] for q in merges)
            or not child.is_finished()
            and info["total_physics_ticks"] != stamp + release + t
            or any(m["tick"] <= stamp for m in merges)
        ):
            raise ValueError("invalid timing or score ledger")
        row[f"live_{t}"] = int(not child.is_finished())
        row[f"score_{t}"] = child.score
        row[f"top_{t}"] = sum(m["result_type"] == p.K - 1 for m in merges)
    row["ticks"] = info["total_physics_ticks"] - stamp
    row["events"] = [
        dict(
            tick=m["tick"] - stamp,
            points=m["points"],
            first=m["first"],
            second=m["second"],
            kind=m["result_type"],
            result=m["result_id"],
        )
        for m in merges
    ]
    return row


def match(q, item, before):
    if item["b"] != q["bin"] or any(
        q[f"live_{t}"] != item[f"live_{t}"]
        or q[f"score_{t}"] != before + item[f"points_{t}"]
        for t in WAITS
    ):
        raise ValueError("different path from the study")


def summarize(rows, inputs, n):
    if [q["bin"] for q in rows] != list(range(n)):
        raise ValueError("unordered or incomplete sweep")
    result = {}
    for t in WAITS:
        live = [q for q in rows if q[f"live_{t}"]]
        ids = {q["bin"] for q in live}
        maximum = max((q[f"score_{t}"] for q in live), default=None)
        result[str(t)] = dict(
            live=sorted(ids),
            best_live=maximum,
            best_count=sum(q[f"score_{t}"] == maximum for q in live),
            live_top=[q["bin"] for q in live if q[f"top_{t}"]],
            all_top=[q["bin"] for q in rows if q[f"top_{t}"]],
            found={s: sorted(set(a) & ids) for s, a in inputs["sets"]["12"].items()},
            centered={lag: b in ids for lag, b in inputs["centers"].items()},
        )
    return dict(
        bins=n,
        target=inputs["target"],
        centers=inputs["centers"],
        candidates=inputs["sets"]["12"],
        stages=result,
        waiting_loss=sum(q["live_28"] - q["live_55"] for q in rows),
        late_gain=sum(q["score_28"] < q["score_55"] and q["live_55"] for q in rows),
        distribution_55=dict(Counter(q["score_55"] for q in rows if q["live_55"])),
    )


def idle(root, limit=55):
    env = root.clone()
    for dt in range(1, limit + 1):
        env.tick()
        if env.is_finished():
            if not env.is_terminated() or env.is_truncated():
                raise ValueError("invalid stop")
            return dt, env.score
    raise ValueError("expected terminal board")


def run(archive, path, folder, *, fine):
    ref = reference(path)
    original = csv_rows(archive / "scores.csv")
    fixed = read_records(archive / "terminal-grid.csv")
    grid, _ = new_world()
    grid.reset(0)
    summary = []
    traces = []
    used = []
    for seed, (turn, a, targets) in CASES.items():
        sample = original["3:w1/7/28", seed]
        env, p, _, actual = prefix(seed, sample)
        before = env.score
        src = fixed[seed, a]
        if (
            a != actual
            or turn != env.frame_state()["turn"] + 1
            or src["final_action"] != a
            or any(fixed[seed, b]["live_28"] for b in range(64))
        ):
            raise ValueError("changed fixed-delay case")
        first = desktop(env, p, a, 0)
        if (
            first["terminal"]
            or env.score != before + src["points_0"]
            or env.frame_state()["current_token"] != src["preview"]
        ):
            raise ValueError("unexpected initial release")
        remaining, final = idle(env)
        if final != int(sample["score"]) or remaining > 28:
            raise ValueError("different original loss")
        info = dict(
            seed=seed,
            turn=turn,
            first=a,
            before=before,
            release_score=env.score,
            next=src["preview"],
            idle_loss_tick=remaining,
            original_score=final,
            stages={},
        )
        for t in (0, 16):
            if remaining <= t:
                continue
            for _ in range(t):
                env.tick()
            state = dict(first_wait=t, score=env.score, grids={})
            for game in (env, grid) if fine else (env,):
                n = game.schema()["actions"]
                proposals = observe(env, p, game)
                rows = [trace(env, p, game, b) for b in range(n)]
                if n == 64:
                    for q in rows:
                        item = ref[seed, t, q["bin"]]
                        if item["preview"] != src["preview"]:
                            raise ValueError("wrong public preview")
                        match(q, item, before)
                        used.append(item)
                    state["examples"] = [rows[b] for b in targets]
                report = summarize(rows, proposals, n)
                state["grids"][str(n)] = report
                traces.append(dict(seed=seed, wait=t, width=n, rows=rows))
                finals = report["stages"]["55"]
                print(
                    seed,
                    t,
                    n,
                    remaining,
                    len(finals["live"]),
                    finals["best_live"],
                    finals["live_top"],
                    finals["found"],
                    flush=True,
                )
            info["stages"][str(t)] = state
        summary.append(info)
    if len(used) != len(ref):
        raise ValueError("unchecked timing paths")
    stem = "fast-rescue" if fine else "fast-rescue-64"
    raw = folder / (stem + "-traces.json")
    write_json(raw, traces)
    return dict(
        usage="selected timing diagnostics, last x only",
        matched=len(used),
        sources={
            k.name: digest(k)
            for k in (archive / "scores.csv", archive / "terminal-grid.csv", PROFILE)
        },
        selected_rows=digest_obj(used),
        traces=digest(raw),
        examples=summary,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("fast_next", type=Path)
    parser.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    parser.add_argument("--output", type=Path, default=Path("../docs/research/v01"))
    parser.add_argument("--small", action="store_true")
    args = parser.parse_args()
    result = run(args.archive, args.fast_next, args.folder, fine=not args.small)
    if args.small:
        write_json(args.folder / "fast-rescue-64.json", result)
    else:
        export(args.output / "fast-rescue.json", result)


if __name__ == "__main__":
    main()
