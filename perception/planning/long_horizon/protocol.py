"""Shared contract for matched training budgets and independent outcome panels."""

import json
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[2] / "configs/long_horizon"


def validate(protocol):
    p = protocol
    if any(
        type(p.get(k)) not in (int, float)
        for k in (
            "max_total_wall_hours",
            "max_total_gpu_hours",
            "max_disk_gb",
            "training_seconds_per_job",
            "training_ticks_per_job",
            "workers",
            "minimum_stage",
            "maximum_stage",
            "decision_batch",
            "schedule_decisions",
            "s0_decisions",
            "checkpoint_epochs",
            "pilot_checkpoint_epochs",
            "checkpoint_seconds",
            "measured_decisions_s",
            "potential_scale",
        )
    ):
        raise ValueError("unresolved resource budget")
    batch = p["decision_batch"]
    epochs = p["stage_epochs"]
    sizes = p["additional_decisions"]
    if (
        type(batch) is not int
        or batch < 1
        or len(epochs) != p["maximum_stage"]
        or epochs != sorted(set(epochs))
        or any(type(x) is not int or x < 1 for x in epochs)
        or not 1 <= p["minimum_stage"] <= len(epochs)
        or sizes != [x * batch for x in epochs]
        or p["auto_extend"] is not False
        or p["evaluate_initial"] is not True
        or not 0 < p["efficiency"]["first_clear"] <= 1
        or p["efficiency"]["score"] <= p["efficiency"]["s0_previous_mean"]
        or p["primary"]["minimum_repeat_train_seeds"] < 2
        or p["primary"]["repeat_gain_required_for_deployment"] is not True
        or p["schedule_decisions"] != p["s0_decisions"]
        or p["schedule_decisions"] != sizes[2]
        or epochs[3] != 2 * epochs[2]
        or p["training_ticks_per_job"] != 80000000
        or not 0 < p["training_seconds_per_job"] <= 3600
        or not 1 <= p["workers"] <= 4
        or p["max_parallel_trainers"] != 1
        or p["worker_threads"] != 1
        or p["checkpoint_epochs"] * batch > 50000
        or p["checkpoint_epochs"] < 1
        or not 10000 <= p["pilot_checkpoint_epochs"] * batch <= 25000
        or not 0 < p["checkpoint_seconds"] <= 3600
        or not 0 < p["max_total_gpu_hours"] <= p["max_total_wall_hours"]
        or p["max_disk_gb"] <= 0
        or p["measured_decisions_s"] <= 0
    ):
        raise ValueError("unsupported schedule")
    panels = p["panel_seed"]
    train = p["spatial_train"] + p["pilot_train"]
    seeds = [*train, *panels.values(), *p["parent_by_train_seed"].values()]
    if (
        len(set(seeds)) != len(seeds)
        or any(type(q) is not int or not 0 < q < 2**31 for q in seeds)
        or not set(map(int, p["parent_by_train_seed"])) <= set(p["spatial_train"])
        or len(p["parent_by_train_seed"]) < 3
        or set(panels) != set(p["panel_games"])
        or p["panel_games"]["val"] < 20
        or p["panel_games"]["test"] < 100
        or min(p["panel_games"][k] for k in ("stage", "confirmation")) < 50
    ):
        raise ValueError("disjoint panels and paired parents required")
    plateau, trans, gates, adopt = (
        p[k] for k in ("plateau", "transition", "gates", "adoption")
    )
    if (
        plateau["count"] < 5
        or plateau["epsilon"] <= 0
        or not 0 < plateau["absolute_slope_per_100k"] < 1
        or not 0 < plateau["support"] < 1
        or not 0 < trans["jump_median"] < 1
        or not 0 < trans["jump_clear"] < 1
        or trans["sustained"] < 3
        or trans["maximum_rise_epochs"] < 1
        or not 0 < trans["family_alpha"] <= 0.05
        or trans["confirmations_per_arm"] < 1
        or gates["unstable_kl"] <= 0
        or gates["unstable_epochs"] < 1
        or gates["stagnation_stages"] < 2
        or not 0 < gates["meaningful_score"] < 1
        or not 0 < gates["meaningful_clear"] < 1
        or not 0 < adopt["relative_score"] < 1
        or not 0 <= adopt["maximum_regression"] < 1
        or adopt["latency_ms"] <= 0
        or adopt["bootstrap"] < 10000
        or p["potential_scale"] not in p["scale_candidates"]
        or not all(0 < q <= 1 for q in p["scale_candidates"])
    ):
        raise ValueError("thresholds")
    return p


def read_protocol():
    return validate(json.loads((FOLDER / "protocol.json").read_bytes()))


def checkpoints(p, until):
    points = {0, 1, until}
    for k in p["stage_epochs"]:
        if k <= until:
            points.add(k)
    points.update(
        range(
            p["pilot_checkpoint_epochs"],
            min(until, p["stage_epochs"][0]) + 1,
            p["pilot_checkpoint_epochs"],
        )
    )
    # Start at the actual P1 boundary. Avoid an uninformative adjacent check on either side of a gate.
    for a, b in zip(p["stage_epochs"][:-1], p["stage_epochs"][1:], strict=True):
        if until <= a:
            break
        hi = min(b, until)
        n = (hi - a + p["checkpoint_epochs"] - 1) // p["checkpoint_epochs"]
        points.update(a + round(i * (hi - a) / n) for i in range(1, n + 1))
    points.discard(p["stage_epochs"][0] - 1)
    return sorted(points)


def panel(p, name, *, replicate=0):
    from planning.state import seed_for

    if name not in p["panel_seed"] or type(replicate) is not int or replicate < 0:
        raise ValueError("unknown panel")
    if name in ("val", "test", "sensor") and replicate:
        raise ValueError("panel cannot be rotated")
    if name == "confirmation" and replicate >= p["transition"]["confirmations_per_arm"]:
        raise ValueError("confirmation allocation exhausted")
    if name == "stage" and replicate >= p["maximum_stage"]:
        raise ValueError("unknown stage")
    count = p["panel_games"][name]
    seed = p["panel_seed"][name]
    if name != "val":
        seed = seed_for("long-horizon-panel", name, seed, replicate)
    return [seed_for("nm-game", "val", seed, i) for i in range(count)]
