"""Stage decisions on frozen, matched runs. Never reads the locked test panel.

The training gate uses *stage boundaries*, not two adjacent validation samples.
The last two fixed evaluations are reported separately. Only the warm arms
have an untreated S0 on the same rotating panel. A scratch run cannot be
called stagnant merely because it did worse than another trained policy.
"""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest, write_json

from .curves import identity, load_segment, read_lines, training
from .detect import confirm, gate, make_point
from .evidence import JOB
from .freeze import ANALYSIS, CORE, PROTOCOL, ensure_core, validate_layout
from .panel_data import policy_tag, read_panel
from .panels import prepare
from .protocol import panel
from .statistics import describe, interval, paired_games, seed_matrix, wilson


def paired_gain(reference, alternative):
    """Jointly resample numerator and denominator when bounding relative gain."""
    score = paired_games({0: reference}, {0: alternative})
    x, y = [seed_matrix({0: rows}, "score")[2][0] for rows in (reference, alternative)]
    n = len(x)
    rng = np.random.default_rng(1113097)
    draws = rng.integers(0, n, size=(PROTOCOL["adoption"]["bootstrap"], n))
    base = x[draws].mean(axis=1)
    delta = (y - x)[draws].mean(axis=1)
    ci = interval(
        np.divide(delta, base, where=base > 0, out=np.full_like(delta, np.nan))
    )
    return dict(score=score, relative_ci=ci, upper_relative=ci[1] if ci else None)


def epoch_rows(folder, run):
    epochs = []
    for name in run["jobs"]:
        path = folder / name
        receipt, _ = identity(path)
        src = path / "epochs.jsonl"
        if digest(src) != receipt["files"][src.name]:
            raise ValueError("unverified optimizer logs")
        epochs.extend(read_lines(src))
    last = run["rows"][-1]["epoch"]
    if [e["epoch"] for e in epochs] != list(range(1, last + 1)) or any(
        q["decisions"] != q["epoch"] * PROTOCOL["decision_batch"] for q in epochs
    ):
        raise ValueError("missing optimizer updates")
    for key in (
        "decisions",
        "total_drops",
        "total_waits",
        "total_ticks",
        "total_episodes",
        "total_updates",
        "total_removals",
        "top_tier_games",
    ):
        if run["counters"][key] != epochs[-1][key]:
            raise ValueError("counter mismatch " + key)
    return epochs


def diagnostics(epochs):
    d = PROTOCOL["gates"]
    streak, high = 0, 0
    for q in epochs:
        streak = streak + 1 if q["kl"] > d["unstable_kl"] else 0
        high = max(high, streak)
    metrics = {}
    for key in (
        "entropy_normalized",
        "kl",
        "grad_norm",
        "loss",
        "clip_fraction",
        "explained_variance",
        "target_std",
        "gae_std",
        "lr",
        "samples_s",
        "spatial_s",
        "shaping_over_score",
        "shaping_abs_p95",
    ):
        values = np.array(
            [q[key] if q.get(key) is not None else np.nan for q in epochs]
        )
        observed = values[np.isfinite(values)]
        if not len(observed):
            continue
        metrics[key] = dict(
            n=len(observed),
            first=float(observed[0]),
            last=float(observed[-1]),
            peak=float(observed.max()),
            low=float(observed.min()),
            mean=float(observed.mean()),
            last_20=float(observed[-20:].mean()),
            first_20=float(observed[:20].mean()),
        )
    return dict(
        epochs=len(epochs),
        max_kl_streak=high,
        unsafe_streak=high >= d["unstable_epochs"],
        invalid=sum(q["invalid"] for q in epochs),
        errors=sum(q["errors"] for q in epochs),
        metrics=metrics,
    )


def assess(run, epochs, groups, events):
    arm, seed, phase = run["arm"], run["train_seed"], run["phase"]
    rows = groups[policy_tag(arm, phase)][seed]
    observed = describe(rows)
    if observed["failures"] or observed["illegal"]:
        raise ValueError("failed fresh evaluation")
    gain = None
    if arm in ("a", "b"):
        base = groups["s0"][seed]
        initial = describe(base)
        if initial["failures"] or initial["illegal"]:
            raise ValueError("failed fresh control")
        gain = paired_gain(base, rows)
    points = [
        make_point(
            run["job"],
            q["epoch"],
            q["added_decisions"],
            run["panels"][q["epoch"]],
            run["contract"],
        )
        for q in run["rows"]
        if q["epoch"] in PROTOCOL["stage_epochs"]
    ]
    if [q.epoch for q in points] != PROTOCOL["stage_epochs"][:phase] or not all(
        q.valid for q in points
    ):
        raise ValueError("missing stage gate")
    info = diagnostics(epochs)
    state = gate(
        PROTOCOL,
        points,
        epochs,
        events=events,
        fresh=gain if gain and gain["upper_relative"] is not None else None,
        resource_blocked=any(
            c["killed"] or c["reasons"][-1] != "completed" for c in run["cost"]
        ),
    )
    if state != "resource_blocked" and (
        info["unsafe_streak"] or info["invalid"] or info["errors"]
    ):
        state = "unstable"
    trend = []
    for point in points:
        trend.append(
            dict(
                epoch=point.epoch,
                steps=point.steps,
                mean=point.mean,
                median=point.median,
                p90=point.tail,
                clear=point.rate,
            )
        )
    report_events = [
        q
        for q in events
        if q["status"] not in ("uncertain", "changing") or q.get("signal")
    ]
    return dict(
        job=run["job"],
        arm=arm,
        seed=seed,
        phase=phase,
        state=state,
        last_checkpoint_gate=run["rows"][-1]["gate"],
        fixed=trend,
        fresh=observed,
        s0_comparison=gain,
        diagnostics=info,
        event_counts=dict(Counter(e["status"] for e in events)),
        events=report_events,
        followup=dict(
            decisions=run["rows"][-1]["added_decisions"],
            seconds=run["rows"][-1]["elapsed_s"],
        ),
        walls=run["cost"],
    )


def confirmation_results(folder, ids, runs):
    """Verify independent panel IDs against their pre/post checkpoints and predeclared order."""
    from .freeze import confirmations

    if not ids:
        return {}
    plan = confirmations(
        folder, runs, "Reconstruct the chronological confirmation allocation."
    )
    if not plan:
        raise ValueError("unexpected confirmations")
    selected = {p["name"]: p for p in plan["models"]}
    pairs = {}
    for job in ids:
        _, study = identity(folder / job)
        ev = study["evaluation"]
        if ev["panel"] != "confirmation" or not ev["pin"]:
            raise ValueError("only independent confirmation panels allowed")
        pin = ev["pin"]
        tag = pin["name"]
        if selected.get(tag) != pin:
            raise ValueError("unexpected confirmation milestone")
        key = (pin["arm"], pin["seed"], pin["candidate"], ev["replicate"])
        phase = tag.split("-")[-1]
        target = pairs.setdefault(key, {})
        if phase in target:
            raise ValueError("duplicate confirmation side")
        target[phase] = read_panel(folder / job)
    results = {}
    for (arm, seed, epoch, ordinal), sides in pairs.items():
        if set(sides) != {"before", "after"}:
            raise ValueError("incomplete confirmation")
        pre, post = sides["before"], sides["after"]
        prepare([pre, post])
        if pre["meta"]["freeze"] != post["meta"]["freeze"]:
            raise ValueError("different confirmation plans")
        [event] = [
            e
            for r in runs
            if r["arm"] == arm and r["train_seed"] == seed
            for e in r["events"]
            if e["epoch"] == epoch and e["status"] == "needs_fresh"
        ]
        used = set(panel(PROTOCOL, "val"))
        for phase in range(PROTOCOL["maximum_stage"]):
            used.update(panel(PROTOCOL, "stage", replicate=phase))
        for rep in range(ordinal):
            used.update(panel(PROTOCOL, "confirmation", replicate=rep))
        results[arm, seed, epoch] = confirm(
            event,
            pre["data"]["clean"],
            post["data"]["clean"],
            PROTOCOL,
            ordinal=ordinal,
            used=used,
        ) | dict(pre_job=pre["meta"]["job"], post_job=post["meta"]["job"])
    return results


def frequency(rows):
    info = []
    for r in rows:
        events = [e for e in r["events"] if e["status"] == "confirmed"]
        first = events[0] if events else None
        info.append(
            dict(
                job=r["job"],
                confirmed=bool(first),
                epoch=first["confirmation"] if first else None,
                interval=first["interval"] if first else None,
                observed=r["followup"],
            )
        )
    count = sum(q["confirmed"] for q in info)
    return dict(confirmed=count, n=len(rows), ci=wilson(count, len(rows)), runs=info)


def recommendation(rows):
    """Resource admission is checked on the Mac separately. This function starts no jobs."""
    states = {q["state"] for q in rows}
    if states & {"unstable", "resource_blocked"}:
        return "safety_hold"
    if {r["phase"] for r in rows} == {PROTOCOL["maximum_stage"]}:
        return "at_cap"
    if any(e["status"] == "needs_fresh" for r in rows for e in r["events"]):
        return "review_confirmation_allocation"
    if states == {"stagnant"}:
        return "stop_stagnant"
    return "paired_extension_if_budgeted"


def campaign(folder, phase, fresh_ids, extra=()):
    if (
        phase not in (3, 4)
        or not fresh_ids
        or not all(JOB.fullmatch(k) for k in [*fresh_ids, *extra])
    ):
        raise ValueError("invalid stage panel request")
    expected = {
        (policy_tag(a, phase), s) for a in CORE for s in ANALYSIS["long"]["train_seeds"]
    }
    expected |= {("s0", s) for s in ANALYSIS["long"]["train_seeds"]}
    evaluations = []
    for job in fresh_ids:
        _, study = identity(folder / job)
        ev = study["evaluation"]
        if ev["panel"] != "stage" or ev["replicate"] != phase - 1:
            raise ValueError("only fresh validation may inform the gate")
        evaluations.append(read_panel(folder / job))
    groups, models = prepare(evaluations)
    parents = {(q["tag"], q["train_seed"]): q["parent"] for q in models}
    if set(parents) != expected:
        raise ValueError("missing fresh group")
    runs = [training(folder / q["parent"]) for q in models if q["tag"] != "s0"]
    ids = sorted({k for r in runs for k in r["jobs"]})
    layout = validate_layout([load_segment(folder / k) for k in ids])
    ensure_core(layout, phase)
    for s in ANALYSIS["long"]["train_seeds"]:
        if parents["s0", s] != layout[3, "a", s]["receipt"]["job"]:
            raise ValueError("unrelated S0 panel")
    confirmations = confirmation_results(folder, extra, runs)
    rows = []
    for r in sorted(runs, key=lambda q: (q["arm"], q["train_seed"])):
        events = [
            confirmations.get((r["arm"], r["train_seed"], e["epoch"]), e)
            for e in r["events"]
        ]
        review = assess(r, epoch_rows(folder, r), groups, events)
        rows.append(review)
    return dict(
        phase=phase,
        protocol=digest_obj(PROTOCOL),
        analysis=digest_obj(ANALYSIS),
        models=models,
        runs=rows,
        recommendation=recommendation(rows),
        frequency={
            arm: frequency([r for r in rows if r["arm"] == arm]) for arm in CORE
        },
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", type=int, choices=(3, 4))
    ap.add_argument("jobs", nargs="+")
    ap.add_argument("--confirmations", nargs="*", default=[])
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial/campaign"))
    args = ap.parse_args()
    report = campaign(args.folder, args.phase, args.jobs, args.confirmations)
    write_json(args.folder.parent / f"gate-p{args.phase}.json", report)
    for row in report["runs"]:
        print(
            row["job"],
            row["arm"],
            row["seed"],
            row["state"],
            row["fresh"]["mean"],
            row["event_counts"],
        )
    print(report["recommendation"])


if __name__ == "__main__":
    main()
