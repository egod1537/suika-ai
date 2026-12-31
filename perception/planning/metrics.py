import numpy as np


def describe(values, prefix="score"):
    x = np.asarray(values, float)
    if not len(x):
        return {}
    return {
        prefix + "_" + k: float(v)
        for k, v in zip(
            ["mean", "median", "std", "p10", "p90"],
            [x.mean(), np.median(x), x.std(), *np.percentile(x, [10, 90])],
            strict=True,
        )
    }


def paired(a, b, seed=1367):
    def scores(rows):
        return {
            r["seed"]: r["score"]
            for r in rows
            if r.get("terminal") and not r.get("error")
        }

    left, right = scores(a), scores(b)
    common = sorted(left.keys() & right.keys())
    if not common:
        return dict(pairs=0)
    d = np.array([left[k] - right[k] for k in common], float)
    rng = np.random.default_rng(seed)
    means = np.concatenate(
        [d[rng.integers(len(d), size=(100, len(d)))].mean(1) for _ in range(30)]
    )
    return dict(
        pairs=len(common),
        mean_delta=float(d.mean()),
        median_delta=float(np.median(d)),
        win_rate=float((d > 0).mean()),
        ci95=np.percentile(means, [2.5, 97.5]).tolist(),
        estimator="paired seed bootstrap, 3000 draws",
    )


def summary(rows, wall):
    normal = [r for r in rows if r["terminal"] and not r["error"]]
    latency = [v for r in rows for v in r.get("latency", [])]
    if latency:
        p50, p95, p99 = map(float, np.percentile(latency, [50, 95, 99]))
    else:
        p50 = p95 = p99 = None

    def total(k):
        return sum(row.get(k, 0) for row in rows)

    return (
        describe([r["score"] for r in normal])
        | describe([r["length"] for r in normal], "episode_length")
        | dict(
            episodes=len(rows),
            terminal=len(normal),
            truncated=sum(r["truncated"] for r in rows),
            errors=sum(r["error"] for r in rows),
            failure_rate=sum(r["error"] for r in rows) / max(1, len(rows)),
            max_tier_rate=sum(r["max_tier"] for r in normal) / len(normal)
            if normal
            else None,
            decisions=total("length"),
            physics_ticks=total("game_ticks"),
            search_ticks=total("ticks"),
            simulations=total("completed"),
            invalid_paths=total("invalid"),
            nodes=total("nodes"),
            seconds=wall,
            episodes_s=len(rows) / wall,
            physics_ticks_s=(total("game_ticks") + total("ticks")) / wall,
            nodes_s=total("nodes") / wall,
            simulations_s=total("completed") / wall,
            decision_p50_ms=p50,
            decision_p95_ms=p95,
            decision_p99_ms=p99,
            restore_ms=total("restore_ms"),
            simulation_ms=total("steps_ms"),
            inference_ms=total("inference_ms"),
        )
    )
