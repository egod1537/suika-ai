"""Additional fixed recipes. Historical study hashes must remain unchanged."""

import json
from copy import deepcopy

from .paths import PROJECT

PARENTS = json.loads((PROJECT / "configs/long_horizon/parents.json").read_bytes())
TOP_HISTORY = "76d344f67b75eef844707d135a64710fb2e142196526570e73b5fe49dff71e63"


def register_strategy(register, recipes):
    template = recipes["nm-a00-long"]
    batches = json.loads(
        (PROJECT / "configs/long_horizon/stage_sources.json").read_bytes()
    )
    for name, plan in batches.items():
        count = sum(ref["n"] for ref in plan["refs"]) + (77 if "rare" in plan else 0)
        if not 1 <= count <= 10000 or plan.get("rare", TOP_HISTORY) != TOP_HISTORY:
            raise ValueError("invalid stage replay plan")
        study = deepcopy(template["options"]["study"])
        study["experiment"].update(
            kind="stage_archive",
            stage="diagnostic",
            id="spatial-stages",
            split="diagnostic",
        )
        study["archive"] = plan
        register(
            "nm-spatial-stages-" + name,
            "rl_eval",
            profile=template["profile_id"],
            workers=1,
            rss=1350,
            disk=160,
            seconds=min(3200, 360 + count // 3),
            episodes=count,
            study=study,
            strategy_job="stage_archive",
        )
    for seed, pin in PARENTS.items():
        study = deepcopy(template["options"]["study"])
        study["experiment"].update(
            kind="baseline", stage="p0", id="lh-baseline", lock=dict(actor=pin["id"])
        )
        study["s0"] = pin
        if seed == "41":
            study["rare_history"] = TOP_HISTORY
        w = 4 if seed == "41" else 1
        register(
            "nm-lh-p0-" + seed,
            "rl_eval",
            profile=template["profile_id"],
            workers=w,
            rss=1450,
            disk=160,
            seconds=1200,
            episodes=24,
            seed=int(seed),
            requires="ppo-run",
            study=study,
            strategy_job="baseline",
        )
    for policy, start, stop in [
        ("ppo", 0, 154),
        *(("score-greedy", i, min(154, i + 40)) for i in range(0, 154, 40)),
    ]:
        study = deepcopy(template["options"]["study"])
        study["experiment"].update(
            kind="high",
            stage="diagnostic",
            id="spatial-high",
            split="diagnostic",
            lock=dict(actor="ad59e17ccb85dc132c3a32138"),
        )
        study["high"] = dict(
            policy=policy,
            start=start,
            stop=stop,
            sha256="869657db23104f4f0c79f91cb2cb02ac839fce9b8888000da86af60d5c0ed9b9",
            dataset="a6d3383a18c03a111f52c3a02",
            stream_offset=1000000,
            streams=8,
            horizons=[5, 20, 50],
        )
        register(
            f"nm-spatial-high-{policy}-{start}",
            "rl_eval",
            profile=template["profile_id"],
            workers=1 if policy == "ppo" else 4,
            rss=1450,
            disk=144,
            seconds=3000,
            episodes=stop - start,
            resumable=True,
            requires="high-actor",
            study=study,
            strategy_job="high",
        )
    from .strategy_training import register_training

    register_training(register, template, PARENTS)
    from .strategy_evaluation import register_evaluation

    register_evaluation(register, template)
    study = deepcopy(template["options"]["study"])
    study["s0"] = PARENTS["41"]
    study["experiment"].update(
        kind="exact", stage="p0", id="lh-exact", lock=dict(actor=study["s0"]["id"])
    )
    register(
        "nm-lh-exact-41",
        "rl_train",
        profile=template["profile_id"],
        workers=4,
        gpu=True,
        rss=1540,
        disk=140,
        driver=1900,
        seconds=300,
        steps=3,
        seed=41,
        requires="ppo-run",
        device="mps",
        study=study,
        strategy_job="exact",
    )
