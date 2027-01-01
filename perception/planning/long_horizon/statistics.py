"""Paired game blocks. Hold the evaluation seed resample common to all train draws."""

import math
from statistics import NormalDist

import numpy as np

DRAWS = 10000


def interval(samples, alpha=0.05):
    a = np.asarray(samples, dtype=float)
    ok = a[np.isfinite(a)]
    if not len(ok) or len(ok) < len(a) * 0.9:
        return None
    return np.quantile(ok, [alpha / 2, 1 - alpha / 2]).tolist()


def paired(a, b, *, alpha=0.05, draws=DRAWS, seed=178927):
    """Return b - a, preserving common columns for crossed training and evaluation seeds."""
    x, z = (np.atleast_2d(np.asarray(v, dtype=float)) for v in (a, b))
    if (
        x.ndim != 2
        or x.shape != z.shape
        or not x.size
        or not np.isfinite([x, z]).all()
        or not 0 < alpha < 1
        or draws < 100
    ):
        raise ValueError("invalid paired outcomes")
    diff = z - x
    n, k = diff.shape
    rng = np.random.default_rng(seed)
    values = np.empty(draws)
    fixed = np.empty(draws)
    for i in range(0, draws, 256):
        size = min(draws - i, 256)
        games = rng.integers(k, size=(size, k))
        runs = rng.integers(n, size=(size, n))
        values[i : i + size] = diff[runs[:, :, None], games[:, None, :]].mean((1, 2))
        fixed[i : i + size] = diff.mean(0)[games].mean(1)
    mean = float(diff.mean())
    sd = float(diff.std(ddof=1)) if diff.size > 1 else 0.0
    return dict(
        delta=mean,
        relative=mean / float(x.mean()) if x.mean() > 0 else None,
        paired_d=mean / sd if sd else None,
        draws=draws,
        alpha=alpha,
        ci=interval(values, alpha),
        env_only_ci=interval(fixed, alpha),
        per_train_seed=diff.mean(1).tolist(),
        train_sd=float(diff.mean(1).std(ddof=1)) if n > 1 else None,
        n_train=n,
        n_games=k,
        wins=int((diff > 0).sum()),
        ties=int((diff == 0).sum()),
    )


def seed_matrix(groups, metric):
    training = sorted(groups)
    seeds = sorted(r["seed"] for r in groups[training[0]])
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("missing or duplicate game")
    rows = []
    for seed in training:
        games = sorted(groups[seed], key=lambda q: q["seed"])
        if [q["seed"] for q in games] != seeds:
            raise ValueError("panel mismatch")
        rows.append([q[metric] for q in games])
    return training, seeds, np.asarray(rows)


def paired_games(a, b, metric="score", **options):
    left = seed_matrix(a, metric)
    right = seed_matrix(b, metric)
    if left[:2] != right[:2]:
        raise ValueError("unpaired training seeds or games")
    return paired(left[2], right[2], **options)


def cluster_mean(groups, values, *, draws=DRAWS, seed=700173):
    """Paired root-level average. Resample source games, keeping all their roots and streams."""
    x = np.asarray(values, float)
    if not len(x):
        return None
    _, indices = np.unique(groups, return_inverse=True)
    count = np.bincount(indices)
    mass = np.bincount(indices, weights=x)
    k = len(count)
    rng = np.random.default_rng(seed)
    means = np.empty(draws)
    for i in range(0, draws, 256):
        draw = rng.integers(k, size=(min(draws - i, 256), k))
        means[i : i + len(draw)] = mass[draw].sum(1) / count[draw].sum(1)
    return dict(
        n=len(x), games=k, mean=float(x.mean()), ci=interval(means) if k > 1 else None
    )


def _weighted_ranker(data):
    """Re-rank ties under each bootstrap multiplicity, including missing clusters."""
    _, code = np.unique(data, return_inverse=True)
    order = np.argsort(code, kind="stable")
    starts = np.flatnonzero(np.r_[True, np.diff(code[order]) != 0])

    def rank(w):
        mass = np.add.reduceat(w[:, order], starts, axis=1)
        centered = np.cumsum(mass, 1) - 0.5 * mass - 0.5 * mass.sum(1, keepdims=True)
        z = centered[:, code]
        weighted = z * np.sqrt(w)
        norm = np.sqrt((weighted * weighted).sum(1, keepdims=True))
        return np.divide(
            weighted, norm, out=np.full_like(weighted, np.nan), where=norm > 0
        )

    return rank


def clustered_spearman(groups, predictors, outcomes, *, draws=2000, seed=7099):
    """One point per snapshot, the average over its common future streams."""
    names, targets = list(predictors), list(outcomes)
    data = np.asarray([*predictors.values(), *outcomes.values()], float)
    n = len(groups)
    if data.shape[1] != n or not np.isfinite(data).all() or n < 2:
        raise ValueError("invalid root set")
    _, index = np.unique(groups, return_inverse=True)
    m = int(index.max()) + 1
    rng = np.random.default_rng(seed)
    rankers = [_weighted_ranker(row) for row in data]
    split = len(names)
    res = np.empty((draws + 1, split, len(targets)))
    for i in range(0, draws + 1, 64):
        k = min(draws + 1 - i, 64)
        counts = rng.multinomial(m, np.full(m, 1 / m), size=k)
        if i == 0:
            counts[0] = 1
        weights = counts[:, index].astype(float)
        values = np.stack([f(weights) for f in rankers], axis=1)
        res[i : i + k] = values[:, :split] @ values[:, split:].transpose(0, 2, 1)
    return {
        key: {
            metric: dict(
                rho=float(res[0, i, j]) if np.isfinite(res[0, i, j]) else None,
                ci=interval(res[1:, i, j]) if m > 1 else None,
                valid=int(np.isfinite(res[1:, i, j]).sum()),
            )
            for j, metric in enumerate(targets)
        }
        for i, key in enumerate(names)
    }


def survival(games, key="drops", horizon=None):
    # KM for gameover. Only administrative limits are censored here.
    rows = [(r[key], r["termination_reason"] == "gameover") for r in games]
    if not rows:
        raise ValueError("empty survival set")
    times = sorted(set(x for x, _ in rows))
    stop = max(times) if horizon is None else min(max(times), horizon)
    last = 0
    s = 1.0
    rmst = 0.0
    curve = [[0, 1.0, len(rows), 0, 0]]
    n = len(rows)
    for t in times:
        if t > stop:
            break
        d = sum(1 for x, status in rows if x == t and status)
        cut = sum(1 for x, status in rows if x == t and not status)
        rmst += (t - last) * s
        s *= 1 - d / n
        curve.append([t, s, n, d, cut])
        n -= d + cut
        last = t
    return dict(horizon=stop, rmst=rmst + (stop - last) * s, curve=curve)


def wilson(count, total, alpha=0.05):
    if not total:
        return None
    p = count / total
    z = NormalDist().inv_cdf(1 - alpha / 2)
    d = 1 + z * z / total
    center = (p + z * z / (2 * total)) / d
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total**2)) / d
    return [max(0.0, center - margin), min(1.0, center + margin)]


def describe(rows, hz=50):
    if not rows:
        raise ValueError("empty panel")
    x = np.asarray([r["score"] for r in rows], float)
    p10, p25, p50, p75, p90 = map(float, np.percentile(x, [10, 25, 50, 75, 90]))
    n = len(x)
    drops = sum(r["drops"] for r in rows)
    ticks = sum(r["ticks"] for r in rows)
    clears = [r["number_removed"] for r in rows]
    first = sum(c > 0 for c in clears)
    repeated = sum(c >= 2 for c in clears)
    over = sum(r["termination_reason"] == "gameover" for r in rows)
    failure = sum(
        r["termination_reason"] in ("error", "observation_failure", "evaluation_budget")
        for r in rows
    )
    times = [v for r in rows for v in r.get("latency_ms", ())]
    return dict(
        n=n,
        mean=float(x.mean()),
        median=p50,
        p10=p10,
        p90=p90,
        p25=p25,
        p75=p75,
        iqr=p75 - p25,
        sd=float(x.std(ddof=1)) if n > 1 else None,
        top10_mean=float(np.sort(x)[-math.ceil(n / 10) :].mean()),
        score_per_drop=float(x.sum() / drops) if drops else None,
        score_per_second=float(x.sum() * hz / ticks) if ticks else None,
        gameover=over / n,
        censored=n - over,
        failures=failure,
        admin_censored=n - over - failure,
        top=sum(int(r["watermelon"]) for r in rows) / n,
        first=first / n,
        first_ci=wilson(first, n),
        repeat=repeated / first if first else None,
        repeat_n=repeated,
        first_n=first,
        clears=sum(clears),
        clear_per_1000=1000 * sum(clears) / drops if drops else None,
        mean_drops=drops / n,
        mean_ticks=ticks / n,
        latency_ms=dict(
            zip(
                ("p50", "p95", "p99"),
                map(float, np.percentile(times, [50, 95, 99])),
                strict=True,
            )
        )
        if times
        else None,
        illegal=sum(r.get("illegal", 0) for r in rows),
    )


def adoption(base, new, paired_score, *, latency=40.0, relative=0.05, tolerance=0.05):
    """Validation selects, a held-out result can qualify or veto that selection."""
    checks = dict(
        positive_ci=paired_score["ci"][0] > 0,
        practical=paired_score["delta"] >= relative * base["mean"]
        if base["mean"] > 0
        else paired_score["delta"] > 0,
        gameover=new["gameover"] <= base["gameover"] + tolerance,
        legal=not new["illegal"] and not new["failures"] and not base["failures"],
        latency=bool(new["latency_ms"] and new["latency_ms"]["p95"] < latency),
    )
    for metric in ("p10", "mean_drops", "first", "clear_per_1000", "repeat"):
        ref, alt = base[metric], new[metric]
        checks[metric] = (
            None if ref is None or alt is None else alt >= (1 - tolerance) * ref
        )
    return dict(
        checks=checks,
        eligible=all(v is not False for v in checks.values()),
        cycles_evaluable=bool(new["first_n"] and base["first_n"]),
    )
