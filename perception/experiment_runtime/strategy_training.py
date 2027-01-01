"""The CLI can choose only a registered arm, paired seed and pre-verified input."""

import json
from copy import deepcopy

from planning.long_horizon.protocol import FOLDER, checkpoints, read_protocol
from planning.spatial.config import NAMES, resolve_arm


def register_training(register, template, parents):
    protocol = read_protocol()
    audits = json.loads((FOLDER / "reproduction.json").read_bytes())
    shared = list(map(int, protocol["parent_by_train_seed"]))
    spatial = protocol["spatial_train"]
    pilot = protocol["pilot_train"]

    def recipe(
        key,
        variant,
        seeds,
        *,
        stage=1,
        arm=None,
        init="scratch",
        scale=None,
        continuation=None,
    ):
        if stage not in (1, 3, 4):
            raise ValueError("unregistered stage boundary")
        options = deepcopy(template["options"])
        study = options["study"]
        experiment = study["experiment"]
        env = study["env"]
        ppo = study["ppo"]
        gpu = study["resources"]
        selected = resolve_arm(variant, scale=scale)
        study["spatial"] = selected
        if selected["feature_mode"] != "none":
            study["model"]["strategy"] = (
                "spatial_control" if variant == "b8control" else "spatial_v0_1"
            )
        until = protocol["stage_epochs"][stage - 1]
        start = protocol["stage_epochs"][2] if stage == 4 else 0
        if (
            ppo["horizon"] * ppo["envs"] != protocol["decision_batch"]
            or env["train_ticks"] != protocol["training_ticks_per_job"]
        ):
            raise ValueError("parent and treatment budgets differ")
        env.update(
            decision_limit_eval=env["max_decisions"], tick_limit_eval=env["max_ticks"]
        )
        budget = protocol["decision_batch"] * until
        quick = protocol["panel_games"]["val"]
        seconds = protocol["training_seconds_per_job"] if stage != 1 else 900
        study["seeds"].update(train=seeds, val=protocol["panel_seed"]["val"])
        experiment.update(
            id=key,
            stage="p" + str(stage),
            budget=budget,
            rollouts=until - start,
            measurements=len(checkpoints(protocol, until)),
            seconds=seconds,
            val_games=quick,
            initialization=init,
        )
        options.update(stage=experiment["stage"], val_games=quick)
        study["design"] = dict(
            protocol=protocol,
            experiment_id="long_horizon_v0_1" if arm else "spatial_v0_1",
            arm=arm or variant,
            initialization=init,
            stage=stage,
            begin_epoch=start,
            end_epoch=until,
            checkpoints=checkpoints(protocol, until),
            s0_reproduction=audits,
            selection="fixed_last",
            schedule_decisions=protocol["schedule_decisions"]
            if arm or stage >= 3
            else budget,
        )
        requires = None
        if init in ("actor", "full"):
            if len(seeds) != 1:
                raise ValueError("one parent per registered fork")
            parent_seed = protocol["parent_by_train_seed"][str(seeds[0])]
            study["s0"] = parents[str(parent_seed)]
            experiment["lock"] = dict(actor=study["s0"]["id"])
            requires = "ppo-run"
        if continuation is not None:
            if stage != 4 or len(seeds) != 1 or init != "resume":
                raise ValueError("invalid stage continuation")
            study["continuation"] = continuation
            experiment["lock"] = dict(actor=continuation["id"])
            requires = "ppo-run"
        gpu["disk_mib"] = 240
        gpu["workers"] = protocol["workers"]
        register(
            "nm-" + key,
            "rl_train",
            profile=template["profile_id"],
            gpu=True,
            workers=gpu["workers"],
            threads=protocol["worker_threads"],
            rss=gpu["trainer_rss_mib"],
            driver=gpu["driver_mib"],
            disk=gpu["disk_mib"],
            seconds=seconds,
            steps=until - start,
            seed=seeds[0],
            resumable=True,
            requires=requires,
            **options,
        )

    all_arms = ("b1", "b2", "b3", "b4", "b5", "b6", "b7", "b8", "b8control", "b9")
    for variant in (*all_arms, "b5o", "b5t", "b3row", "b2opp", "b11"):
        recipe(f"spatial-{variant}-pilot", variant, pilot)
    for variant in all_arms:
        recipe(f"spatial-{variant}-long", variant, spatial, stage=3)
    for mode in ("fixed", "norm"):
        for name in NAMES:
            v = f"b10-{mode}-{name}"
            recipe(f"spatial-{v}-pilot", v, pilot)
    for scale in protocol["scale_candidates"]:
        if scale == protocol["potential_scale"]:
            continue
        suffix = f"s{round(100 * scale):03}"
        for variant in ("b2", "b3", "b4", "b5", "b6", "b7"):
            recipe(f"spatial-{variant}-{suffix}-pilot", variant, pilot, scale=scale)
            recipe(
                f"spatial-{variant}-{suffix}-long",
                variant,
                spatial,
                stage=3,
                scale=scale,
            )
    for arm, variant in (("a", "b1"), ("b", "b7")):
        for kind in ("actor", "full"):
            recipe(f"lh-{arm}-{kind}-pilot", variant, shared[:1], arm=arm, init=kind)
        for seed in shared:
            parent = protocol["parent_by_train_seed"][str(seed)]
            recipe(
                f"lh-{arm}-{parent}", variant, [seed], arm=arm, init="actor", stage=3
            )
    recipe("lh-c", "b7", shared, arm="c", stage=3)
    recipe("lh-d", "b1", shared, arm="d", stage=3)
    # Only certified P3 inputs can create a P4 entry. No default uses a mutable latest symlink.
    path = FOLDER / "continuations.json"
    if path.is_file():
        for pin in json.loads(path.read_bytes()):
            arm = pin["arm"]
            if arm not in ("a", "b", "c", "d") or pin["seed"] not in shared:
                raise ValueError("unpaired extension")
            recipe(
                f"lh-{arm}-{pin['seed']}-p4",
                "b7" if arm in ("b", "c") else "b1",
                [pin["seed"]],
                stage=4,
                arm=arm,
                init="resume",
                continuation=pin,
            )
