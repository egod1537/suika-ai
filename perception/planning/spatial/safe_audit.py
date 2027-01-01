"""AI-study 01. Re-score recorded decisions without stepping or reading held-out games."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest, write_json
from planning.long_horizon.statistics import cluster_mean

from .config import StrategyConfig

ARMS = ("g0", "g1")
HORIZONS = (1, 5, 20)


def safe_actions(trial, scale=0.2):
    """Stable argmax in the original shuffled order. Retain a last scoring move if trapped."""
    actions = trial["options"]
    terminal = np.asarray(trial["terminal"])
    raw = np.asarray(trial["raw"], float)
    tail = np.asarray(trial["e"], float)
    if (
        not actions
        or len(set(actions)) != len(actions)
        or terminal.dtype != bool
        or any(q.shape != (len(actions),) for q in (raw, tail, terminal))
        or not np.isfinite([raw, tail]).all()
        or not np.isfinite([trial["root"], scale]).all()
        or (tail[terminal] != 0).any()
    ):
        raise ValueError("invalid search trace")
    gain = raw / 48.0
    scores = (gain, gain + scale * (tail - trial["root"]))
    live = ~terminal
    out = {"all_terminal": bool(terminal.all()), "live": int(live.sum())}
    for key, score in zip(ARMS, scores, strict=True):
        i = int(score.argmax())
        if actions[i] != trial[key]:
            raise ValueError("cannot reproduce original tie or rank")
        j = i if out["all_terminal"] else int(np.where(live, score, -np.inf).argmax())
        out[key] = actions[i]
        out[key + "_terminal"] = bool(terminal[i])
        out[key + "_safe"] = actions[j]
        out[key + "_cost"] = float(raw[i] - raw[j])
    return out


def paired_delta(record, streams):
    """Include zero outcomes on identical actions. Never impute a new action's continuation."""
    trial = record["trial"]
    fields = [(h, k) for h in HORIZONS for k in ("score", "survived")]
    if trial["g0"] == trial["g1"]:
        return {f"{k}_{h}": 0.0 for h, k in fields}
    x, y = (record["outcomes"][key] for key in ARMS)
    if not len(x) == len(y) == streams:
        raise ValueError("missing continuations")
    for stream, (a, b) in enumerate(zip(x, y, strict=True)):
        u, v = a["tokens"], b["tokens"]
        if u[: len(v)] != v[: len(u)]:
            raise ValueError("different future tokens")
        for key, item in zip(ARMS, (a, b), strict=True):
            t = trial["options"].index(trial[key])
            if (
                item["stream"] != stream
                or item["actions"][0] != trial[key]
                or tuple(o["horizon"] for o in item["outcomes"]) != HORIZONS
                or item["outcomes"][0]["score"] != trial["raw"][t]
                or item["outcomes"][0]["survived"] == trial["terminal"][t]
            ):
                raise ValueError("branch replay disagrees with trace")
    return {
        f"{k}_{h}": float(
            np.mean(
                [
                    float(b["outcomes"][i][k]) - float(a["outcomes"][i][k])
                    for a, b in zip(x, y, strict=True)
                ]
            )
        )
        for i, h in enumerate(HORIZONS)
        for k in ("score", "survived")
    }


def effects(rows, draws):
    if not rows:
        return None
    ids = [row["episode"] for row in rows]
    return dict(
        n=len(rows),
        episodes=len(set(ids)),
        **{
            key: cluster_mean(ids, [row["delta"][key] for row in rows], draws=draws)
            for key in rows[0]["delta"]
        },
    )


def summary(rows, draws):
    possible = [row for row in rows if not row["all_terminal"]]
    live = [
        row for row in possible if not row["g0_terminal"] and not row["g1_terminal"]
    ]
    report = dict(
        roots=len(rows),
        live_possible=len(possible),
        all_terminal=len(rows) - len(possible),
        mixed=sum(0 < row["live"] < 64 for row in rows),
        both_live=effects(live, draws),
        both_live_disagree=effects(
            [row for row in live if row["g0"] != row["g1"]], draws
        ),
        safe_disagree=sum(row["g0_safe"] != row["g1_safe"] for row in rows),
    )
    for key in ARMS:
        changes = [r for r in possible if r[key + "_terminal"]]
        report[key] = dict(
            avoidable=len(changes),
            share_possible=len(changes) / len(possible) if possible else None,
            share_all=len(changes) / len(rows) if rows else None,
            forgone_immediate_raw=float(np.mean([q[key + "_cost"] for q in changes]))
            if changes
            else None,
            examples=[
                r["index"] for r in sorted(changes, key=lambda r: -r[key + "_cost"])[:5]
            ],
        )
    return report


def audit(folder, count, draws=10000, include_test=False):
    def read(name):
        return json.loads((folder / name).read_bytes())

    manifest = read("branches/manifest.json")
    spec = manifest["spec"]
    if (
        spec["implementation"] != "spatial-search-v1"
        or spec["settings"] != StrategyConfig().as_dict()
        or spec["g_width"] != 64
        or spec["streams"] != 8
        or spec["source"] != digest(folder / "snapshots.json")
        or manifest["signature"] != digest_obj(spec)
    ):
        raise ValueError("different branch contract")
    bank = read("snapshots.json")
    if not 0 < count <= len(bank):
        raise ValueError("invalid count")
    rows = []
    for i, root in enumerate(bank[:count]):
        if not include_test and root["split"] == "test":
            continue
        item = read(f"branches/{i:04}.json")
        if (
            i != root["index"]
            or item["snapshot"] != root["state_hash"]
            or item["contract"] != manifest["signature"]
            or len(item["trial"]["options"]) != 64
            or item["trial"]["calls"] != 64
        ):
            raise ValueError("unmatched branch")
        rows.append(
            dict(
                index=i,
                episode=root["episode_seed"],
                phase=root["phase"],
                split=root["split"],
                **safe_actions(item["trial"], spec["settings"]["potential_scale"]),
                delta=paired_delta(item, spec["streams"]),
            )
        )
    return dict(
        source=manifest["signature"],
        include_test=include_test,
        draws=draws,
        total=summary(rows, draws),
        by_phase={
            k: summary([q for q in rows if q["phase"] == k], draws)
            for k in sorted({r["phase"] for r in rows})
        },
        rows=rows,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    ap.add_argument("--count", type=int, default=200)
    ap.add_argument("--include-test", action="store_true")
    args = ap.parse_args()
    report = audit(args.folder, args.count, include_test=args.include_test)
    panel = "all" if args.include_test else "dev"
    write_json(args.folder / f"safe-{args.count}-{panel}.json", report)
    print(report["total"])
