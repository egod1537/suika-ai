"""Release the paired saved-board comparison without model paths or future streams."""

import argparse
from pathlib import Path

import numpy as np

from perception.data.schemas import digest

from .curves import read
from .freeze import ANALYSIS, PROTOCOL
from .policy_bank import POLICIES, contract, label, make_spec
from .policy_comparison import LABELS, load_data, summarize
from .public_records import check_ids, export, subset, table

COHORT = tuple(ANALYSIS["long"]["train_seeds"])
LEVELS = {3: POLICIES[:5], 4: POLICIES}
FIELDS = (
    "entropy",
    "probability",
    "score_5",
    "survived_5",
    "score_20",
    "survived_20",
    "score_50",
    "survived_50",
    "own_gain_20",
    "chains_20",
    "high_gain_20",
    "births_50",
    "clears_50",
    "drops_50",
    "margin_20",
)
ROOT_KEYS = ("index", "episode_seed", "phase", "split")


def matched_models(report, arms, seeds, specs):
    """Require the actual last actors listed in the public training receipts."""
    trained = {}
    for m in report["models"]:
        design = m["design"]
        arm = design["arm"] + str(design["stage"])
        key = arm, m["seed"]
        if arm in arms and key[1] in seeds:
            if key in trained or design["selection"] != "fixed_last":
                raise ValueError("ambiguous policy selection")
            trained[key] = m
    expected = {label(a, s) for a in arms for s in seeds}
    if set(specs) != expected:
        raise ValueError("unmatched policy cohort")
    for a in arms:
        for s in seeds:
            if a == "s0":
                continue
            actual = specs[label(a, s)]
            planned = trained.get((a, s))
            if (
                planned is None
                or actual["job"] != planned["job"]
                or actual["sha"] != planned["hashes"]["actor"]
            ):
                raise ValueError("policy not in published training receipts")
    check_ids([p["job"] for p in specs.values()])


def records(roots, arms, seeds, values, actions):
    ids = {q["index"] for q in roots}
    if (
        not ids
        or len(ids) != len(roots)
        or any(q["split"] not in ("train", "val") for q in roots)
    ):
        raise ValueError("expected distinct development roots")
    keys = [LABELS.index(k) for k in FIELDS]
    out = []
    for a in arms:
        shape = len(seeds), len(roots)
        b, v = actions[a], values[a]
        if (
            b.shape != shape
            or v.shape != (*shape, len(LABELS))
            or not np.isfinite(v).all()
            or not np.issubdtype(b.dtype, np.integer)
            or b.min() < 0
            or b.max() > 511
        ):
            raise ValueError("invalid action or policy columns")
        for j, s in enumerate(seeds):
            for i, q in enumerate(roots):
                out.append(
                    dict(
                        **subset(q, ROOT_KEYS),
                        policy=a,
                        train_seed=s,
                        action=int(b[j, i]),
                        **dict(zip(FIELDS, v[j, i, keys].tolist(), strict=True)),
                    )
                )
    return out


def release(folder, out, stage):
    bank, sig = contract(folder)
    roots = [q for q in bank if q["split"] != "test"]
    if (len(bank), len(roots), len({q["episode_seed"] for q in roots})) != (
        1000,
        840,
        210,
    ):
        raise ValueError("wrong source or split")
    arms = LEVELS[stage]
    models, receipts, values, actions = load_data(folder, sig, roots, arms, COHORT)
    training = read(out / "training-runs.json")
    matched_models(training, arms, COHORT, models)
    jobs = [models[label(a, s)]["job"] for a in arms if a != "s0" for s in COHORT]
    originals = [PROTOCOL["parent_by_train_seed"][str(s)] for s in COHORT]
    actual = make_spec(folder, jobs, originals)
    if {label(*k): v for k, v in actual.items()} != models:
        raise ValueError("stored policy differs from final actor")
    public = {k: subset(v, ("job", "sha")) for k, v in models.items()}
    result = summarize(roots, sig, arms, COHORT, public, receipts, values, actions)
    rows = records(roots, arms, COHORT, values, actions)
    dest = out / f"policy-p{stage}.csv"
    export(dest, table(tuple(rows[0]), rows))
    export(dest.with_suffix(".json"), dict(**result, rows_sha256=digest(dest)))
    print(stage, len(rows), len(result["paired"]), "contrasts")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", type=int, choices=LEVELS)
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    ap.add_argument("--out", type=Path, default=Path("../docs/research/v01"))
    args = ap.parse_args()
    release(args.folder, args.out, args.stage)
