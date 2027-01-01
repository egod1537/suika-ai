"""Release the whole confirmatory 16-position panel only after replay verification."""

import argparse
from pathlib import Path
from statistics import mean, median

import numpy as np

from experiment_runtime.contracts import digest_obj
from experiment_runtime.studies import CLASSIC
from perception.data.schemas import digest
from planning.long_horizon.public_records import export, table
from planning.long_horizon.statistics import paired
from planning.state import seed_for

from .one_step_confirm import ARMS, PLAN, WIDTH, N, design, new_world, read, receive
from .stage_replay import replay

PAIRS = (("one0", "one1"), ("one0", "tie"), ("tie", "one1"))
METRICS = (
    "score",
    "drops",
    "ticks",
    "watermelon",
    "clears",
    "live_mass",
    "W_live",
    "W_held",
    "WM_live",
    "WM_held",
    "WW_live",
)


def decisions(path, nodes):
    calls = ticks = changes = ties = equal = lost = cost = blocked = 0
    seconds = 0.0
    for i in path:
        z = nodes[i]
        a, b, c = (z["choices"][k] for k in ARMS)
        loss = z["raw"][a] - z["raw"][c]
        calls += WIDTH
        ticks += z["ticks"]
        seconds += z["elapsed"]
        changes += a != c
        ties += a != b
        equal += a != c and loss == 0
        lost += loss > 0
        cost += loss
        blocked += all(z["end"])
    return {
        "calls": calls,
        "search_ticks": ticks,
        "shared_search_s": seconds,
        "one1_changes": changes,
        "ties_reordered": ties,
        "one1_changed_at_same_gain": equal,
        "one1_lower_gain": lost,
        "foregone_immediate_points": cost,
        "all_terminal": blocked,
    }


def observe(env, p, sample):
    rows = []
    for k in ARMS:
        g = sample["arms"][k]
        proof = replay(env, p, g, save=False)
        f = proof["row"]
        if g["terminal"] != f["gameover"] or len(f["clears"]) != g["clears"]:
            raise ValueError("different replay ending")
        row = {
            name: g[name]
            for name in ("episode", "arm", "seed", "score", "drops", "ticks", "clears")
        }
        row.update(
            {
                "watermelon": int(g["top"]),
                "censored": int(g["censored"]),
                "live_mass": f["live_mass"],
                "total_mass": f["total_mass"],
                "actions_hash": digest_obj(g["actions"]),
                "tokens_hash": digest_obj(g["tokens"]),
                "final_hash": env.state_hash(),
                **decisions(g["path"], sample["nodes"]),
            }
        )
        for stage in ("W", "WM", "WW"):
            row[stage + "_live"] = int(stage in f["eligible"])
            row[stage + "_held"] = int(stage in f["held"])
        rows.append(row)
    return rows


def arm(block):
    def total(k):
        return sum(r[k] for r in block)

    drops = total("drops")
    scores = [r["score"] for r in block]
    return {
        "n": len(scores),
        "mean": mean(scores),
        "median": median(scores),
        "p10": float(np.quantile(scores, 0.1)),
        "p90": float(np.quantile(scores, 0.9)),
        "max": max(scores),
        "mean_drops": drops / len(block),
        "total_drops": drops,
        "mean_ticks": total("ticks") / len(block),
        "search_ticks_per_drop": total("search_ticks") / drops,
        "calls_per_drop": total("calls") / drops,
        **{
            k: total(k)
            for k in (
                "watermelon",
                "clears",
                "censored",
                "W_live",
                "W_held",
                "WM_live",
                "WM_held",
                "WW_live",
                "one1_changes",
                "ties_reordered",
                "one1_changed_at_same_gain",
                "one1_lower_gain",
                "foregone_immediate_points",
                "all_terminal",
            )
        },
    }


def parse(row):
    string = {"arm", "actions_hash", "tokens_hash", "final_hash"}
    r = {
        k: v if k in string else float(v) if k == "shared_search_s" else int(v)
        for k, v in row.items()
    }
    n = r["drops"]
    if (
        n <= 0
        or r["calls"] != n * WIDTH
        or r["search_ticks"] < r["calls"]
        or r["shared_search_s"] <= 0
        or r["one1_changes"] != r["one1_changed_at_same_gain"] + r["one1_lower_gain"]
        or not 0
        <= r["one1_changed_at_same_gain"]
        <= r["ties_reordered"]
        <= r["one1_changes"]
        <= n
        or not 0 <= r["one1_lower_gain"] <= r["foregone_immediate_points"]
        or r["all_terminal"] not in (0, 1)
        or r["censored"] not in (0, 1)
        or r["watermelon"] not in (0, 1)
        or not 0 <= r["live_mass"] <= r["total_mass"]
        or not 0 <= r["WW_live"] <= r["WM_live"] <= r["W_live"] <= 1
        or not 0 <= r["WM_held"] <= r["W_held"] <= r["watermelon"]
        or any(r[k + "_held"] > r[k + "_live"] for k in ("W", "WM", "WW"))
        or r["score"] < 0
        or r["clears"] < 0
    ):
        raise ValueError("different budget or illegal episode")
    return r


def report(records, cfg):
    if len(records) != N * len(ARMS) or cfg["games"] != N:
        raise ValueError("all assigned games required")
    groups = {a: [] for a in ARMS}
    unique = set()
    outcomes = {}
    for n, raw in enumerate(records):
        r = parse(raw)
        i, j = divmod(n, len(ARMS))
        if (
            r["episode"] != i
            or r["arm"] != ARMS[j]
            or r["seed"] != seed_for(cfg["seed_domain"], i)
        ):
            raise ValueError("different assignment")
        unique.add(r["seed"])
        key = (r["seed"], r["actions_hash"])
        facts = (
            r["tokens_hash"],
            r["final_hash"],
            r["censored"],
            *(r[k] for k in METRICS),
        )
        if outcomes.setdefault(key, facts) != facts:
            raise ValueError("same actions, inconsistent history")
        groups[r["arm"]].append(r)
    if len(unique) != N:
        raise ValueError("duplicate seed")
    summaries = {k: arm(b) for k, b in groups.items()}
    contrasts = {}
    for a, b in PAIRS:
        contrasts[b + "-" + a] = {
            k: paired(*[[r[k] for r in groups[t]] for t in (a, b)]) for k in METRICS
        }
    primary = contrasts["one1-one0"]["score"]
    gates = {
        "positive_ci": primary["ci"][0] > 0,
        "at_least_five_percent": primary["delta"] >= summaries["one0"]["mean"] * 0.05,
        "all_terminal": all(s["censored"] == 0 for s in summaries.values()),
    }
    return {
        "assigned": N,
        "primary": primary,
        "gates": gates,
        "meets_score_rule": all(gates.values()),
        "arms": summaries,
        "pairs": contrasts,
    }


def publish(folder, out):
    tasks = design(folder)
    cfg = read(PLAN)
    env, p = new_world()
    rows = []
    physical = elapsed = 0
    for n, task in enumerate(tasks, 1):
        sample = receive(task)
        rows.extend(observe(env, p, sample))
        physical += len(sample["nodes"]) * WIDTH
        elapsed += sample["elapsed"]
        if n % 8 == 0:
            print("replayed", n, N, flush=True)
    data = report(rows, cfg)
    dest = out / "one-step-confirm.csv"
    export(dest, table(tuple(rows[0]), rows))
    export(
        dest.with_suffix(".json"),
        data
        | {
            "rows_sha256": digest(dest),
            "plan": digest_obj(cfg),
            "signature": tasks[0][1],
            "profile": digest(CLASSIC),
            "physical_calls": physical,
            "logical_calls": sum(r["calls"] for r in rows),
            "task_seconds": elapsed,
            "replayed": len(rows),
            "scope": "Only final score one1 minus one0 is primary. One observed trial per assigned environment seed and fixed rule. Time counts the shared evaluator including all three rankings. Summed task time is not elapsed wall time. Search outcomes confer no policy-only deployment qualification.",
        },
    )
    print("primary", data["primary"])
    print("gates", data["gates"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    ap.add_argument("--out", type=Path, default=Path("../docs/research/v01"))
    args = ap.parse_args()
    publish(args.folder, args.out)
