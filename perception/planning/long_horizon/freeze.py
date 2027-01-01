"""Build explicit, read-only model lists from verified training evidence.

The scheduler never discovers a 'best' policy by scanning directories. A plan
is created on the analysis host and reviewed and versioned before evaluation.
"""

import argparse
from pathlib import Path

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import write_json

from .curves import load_segment, read
from .evidence import JOB
from .protocol import FOLDER, read_protocol

PROTOCOL = read_protocol()
ANALYSIS = read(FOLDER / "analysis_plan.json")
CORE = ("a", "b", "c", "d")
SOURCES = read(FOLDER / "parents.json")
VARIANTS = {"a": "b1", "b": "b7", "c": "b7", "d": "b1"}
TARGETS = {
    "stage": "fresh_baselines.json",
    "test": "frozen_tests.json",
    "confirmation": "confirmations.json",
    "extend": "continuations.json",
}


def validate_layout(segments):
    if not segments:
        raise ValueError("empty cohort")
    reference = segments[0]["meta"]
    independent = {}
    groups = {}
    for seg in segments:
        meta = seg["meta"]
        d = meta["design"]
        arm = d["arm"]
        stage = d["stage"]
        seed = meta["train_seed"]
        fork = meta["initialization"]
        key = (stage, arm, seed)
        if key in groups or stage not in (3, 4) or meta["lookahead"] != 0:
            raise ValueError("duplicate, pilot or non-policy checkpoint")
        if any(
            meta[k] != reference[k]
            for k in (
                "schema",
                "env",
                "env_profile",
                "trainer",
                "fixed_panel",
                "action_space",
                "physics_hz",
            )
        ):
            raise ValueError("incomparable world or policy inputs")
        if (
            arm not in (*CORE, "b1", "b4", "b6", "b7")
            or meta["strategy"]["config"]["potential_scale"]
            != PROTOCOL["potential_scale"]
            or meta["strategy"]["reward_mode"]
            != ("score" if arm in ("a", "d", "b1") else "potential")
            or meta["strategy"]["arm"] != VARIANTS.get(arm, arm)
            or meta["strategy"]["feature_mode"] != "none"
        ):
            raise ValueError("incompatible treatment")
        if stage == 4:
            if (
                fork["mode"] != "resume"
                or arm not in CORE
                or fork["previous"]["seed"] != seed
                or fork["previous"]["arm"] != arm
            ):
                raise ValueError("unexpected P4 lineage")
        elif arm in ("a", "b"):
            parent = PROTOCOL["parent_by_train_seed"][str(seed)]
            pin = SOURCES[str(parent)]
            if (
                fork["mode"] != "actor"
                or fork["parent"] != pin
                or not fork["critic_reset"]
                or not fork["optimizer_reset"]
                or fork["optimizer_slots"] != 0
                or fork["rollout_reused"]
                or fork["pretrain"]["decisions"] != PROTOCOL["s0_decisions"]
                or fork["pretrain"]["seed"] != parent
            ):
                raise ValueError("unexpected warm-start fork")
            independent[seed] = pin["sha256"]
        elif fork["mode"] != "scratch" or fork["pretrain"] or fork["rollout_reused"]:
            raise ValueError("unexpected scratch fork")
        groups[key] = seg
    if len(set(independent.values())) != len(independent):
        raise ValueError("shared pretraining parent")
    for (stage, arm, seed), seg in groups.items():
        ref = (
            "a"
            if arm in ("a", "b")
            else "d"
            if seed in ANALYSIS["long"]["train_seeds"]
            else "b1"
        )
        other = groups.get((stage, ref, seed))
        if other is None:
            raise ValueError("missing paired reference")
        if stage == 3:
            l, r = [x["meta"]["initialization"] for x in (seg, other)]
            if l["actor_hash"] != r["actor_hash"] or l["model_hash"] != r["model_hash"]:
                raise ValueError("different initialization")
            if (
                not seg["initial_actions"]
                or seg["initial_actions"] != other["initial_actions"]
                or seg["games"][0] != other["games"][0]
            ):
                raise ValueError("initial actions or scores differed")
        else:
            previous = groups.get((3, arm, seed))
            if previous is None or seg["meta"]["initialization"][
                "previous"
            ] != continuation(previous):
                raise ValueError("different P3 checkpoint")
    return groups


def continuation(segment):
    m = segment["meta"]
    if m["design"]["stage"] != 3 or m["design"]["arm"] not in CORE:
        raise ValueError("only the primary groups can continue to P4")
    rec = segment["receipt"]
    src = rec["artifacts"]["latest"]
    if src["sha256"] != segment["rows"][-1]["sha256"]:
        raise ValueError("last checkpoint not certified")
    return dict(
        job=m["job_id"],
        id=src["id"],
        sha256=src["sha256"],
        index_sha256=m["checkpoint_index_hash"],
        arm=m["design"]["arm"],
        seed=m["train_seed"],
    )


def pin(segment, *, name=None, epoch=None, replicate=0):
    meta = segment["meta"]
    seed = meta["train_seed"]
    a = meta["design"]["arm"]
    phase = meta["design"]["stage"]
    rec = segment["receipt"]
    source = rec["artifacts"]["actor" if epoch is None else "checkpoint-index"]
    result = dict(
        arm=a,
        name=name or f"{a}-p{phase}-{seed}",
        actor=source["id"],
        job=rec["job"],
        seed=seed,
        sha256=source["sha256"],
    )
    if epoch is not None:
        matches = [q for q in segment["rows"] if q["epoch"] == epoch and q["valid"]]
        if len(matches) != 1:
            raise ValueError("missing milestone")
        result.update(epoch=epoch, state_sha256=matches[0]["sha256"])
    if replicate:
        result["replicate"] = replicate
    return result


def parents(groups, phase=None):
    out = []
    for seed in ANALYSIS["long"]["train_seeds"]:
        seg = groups[3, "a", seed]
        name = f"s0-{seed}" if phase is None else f"s0-p{phase}-{seed}"
        out.append(
            pin(seg, name=name, epoch=0, replicate=0 if phase is None else phase - 1)
        )
    return out


def ensure_core(groups, stage):
    expected = {(stage, a, s) for a in CORE for s in ANALYSIS["long"]["train_seeds"]}
    if not expected <= set(groups):
        raise ValueError("incomplete long-horizon comparison")


def build_plan(groups, kind, *, stages=(3, 4), note=""):
    if kind == "extend":
        ensure_core(groups, 3)
        return [
            continuation(v)
            for (phase, arm, _), v in sorted(groups.items())
            if phase == 3 and arm in CORE
        ]
    if kind == "test":
        ensure_core(groups, 3)
        if 4 in stages:
            ensure_core(groups, 4)
        chosen = [
            pin(seg)
            for (stage, arm, seed), seg in sorted(groups.items())
            if stage in stages
        ]
        chosen.extend(parents(groups))
    elif kind == "stage":
        ensure_core(groups, 3)
        chosen = [q for phase in stages for q in parents(groups, phase)]
    else:
        raise ValueError("unknown plan type")
    return lock(kind, chosen, note)


def lock(kind, chosen, note):
    if (
        not chosen
        or len({r["name"] for r in chosen}) != len(chosen)
        or not note.strip()
    ):
        raise ValueError("empty selection or duplicate label")
    identities = {
        (r.get("state_sha256", r["sha256"]), r.get("replicate", 0)) for r in chosen
    }
    if len(identities) != len(chosen):
        raise ValueError("duplicate policy on the same seeds")
    return dict(
        protocol=digest_obj(PROTOCOL),
        analysis=digest_obj(ANALYSIS),
        panel=kind,
        selection=note,
        models=chosen,
    )


def confirmations(folder, runs, note):
    """Allocate the first eligible events per arm, keeping all rejected events in the report."""
    candidates = {}
    for r in runs:
        for e in r["events"]:
            if e["status"] != "needs_fresh":
                continue
            key = (r["arm"], e["confirmation"], r["train_seed"], e["epoch"])
            candidates.setdefault(key, (r, e))
    counts = {}
    pins = []
    for key, (run, event) in sorted(candidates.items()):
        arm = key[0]
        ordinal = counts.get(arm, 0)
        if ordinal >= PROTOCOL["transition"]["confirmations_per_arm"]:
            continue
        counts[arm] = ordinal + 1
        for side, epoch in (
            ("before", event["baseline"]["reference"]),
            ("after", event["confirmation"]),
        ):
            [q] = [q for q in run["rows"] if q["epoch"] == epoch]
            seg = load_segment(folder / q["job_id"])
            row = pin(
                seg, name=f"{arm}-{ordinal}-{side}", epoch=epoch, replicate=ordinal
            )
            row["candidate"] = event["epoch"]
            pins.append(row)
    return lock("confirmation", pins, note) if pins else None


def frozen_write(target, data):
    if target.exists():
        if read(target) != data:
            raise ValueError("existing plan differs")
        return
    target.parent.mkdir(exist_ok=True, parents=True)
    write_json(target, data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=tuple(TARGETS))
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial/campaign"))
    ap.add_argument("--output", type=Path)
    ap.add_argument(
        "--note",
        default="Predeclared final update at each matched budget, including original S0 controls.",
    )
    ap.add_argument("--stages", type=int, nargs="+", default=[3, 4], choices=(3, 4))
    ap.add_argument("jobs", nargs="+")
    a = ap.parse_args()
    if any(not JOB.fullmatch(j) for j in a.jobs) or len(set(a.jobs)) != len(a.jobs):
        raise ValueError("explicit distinct jobs required")
    groups = validate_layout([load_segment(a.folder / j) for j in a.jobs])
    if a.kind == "confirmation":
        from .curves import training

        data = confirmations(a.folder, [training(a.folder / j) for j in a.jobs], a.note)
        if not data:
            print("No sustained transition requires confirmation")
            return
    else:
        data = build_plan(groups, a.kind, stages=tuple(a.stages), note=a.note)
    target = a.output or FOLDER / TARGETS[a.kind]
    frozen_write(target, data)
    print(
        target,
        len(data if isinstance(data, list) else data["models"]),
        digest_obj(data),
    )


if __name__ == "__main__":
    main()
