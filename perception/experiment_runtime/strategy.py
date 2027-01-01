"""Additional fixed recipes. Historical study hashes must remain unchanged."""

import json
from copy import deepcopy

from .paths import PROJECT

PARENTS = json.loads((PROJECT / "configs/long_horizon/parents.json").read_bytes())
TOP_HISTORY = "76d344f67b75eef844707d135a64710fb2e142196526570e73b5fe49dff71e63"


def register_strategy(register, recipes):
    template = recipes["nm-a00-long"]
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
