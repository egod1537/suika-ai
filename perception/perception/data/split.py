import random


def split_episodes(episodes, seed=42):
    """Union related seeds, replay roots, branches and recording sessions transitively."""
    parents = list(range(len(episodes)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    seen = {}
    for i, ep in enumerate(episodes):
        for key in ("episode_id", "seed", "branch_root", "session", "replay"):
            if ep.get(key) is not None:
                previous = seen.setdefault((key, ep[key]), i)
                parents[root(i)] = root(previous)
    groups = {}
    for i, ep in enumerate(episodes):
        groups.setdefault(root(i), []).append(ep["episode_id"])
    groups = list(groups.values())
    random.Random(seed).shuffle(groups)
    n = len(groups)
    holdout = max(1, round(n * 0.1)) if n >= 3 else 0
    folds = (
        groups[: n - 2 * holdout],
        groups[n - 2 * holdout : n - holdout],
        groups[n - holdout :],
    )
    return {
        name: [e for group in fold for e in group]
        for name, fold in zip(("train", "val", "test"), folds)
    }
