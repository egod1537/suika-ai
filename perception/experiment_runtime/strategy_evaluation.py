"""Evaluate sealed policies and only those approved for the locked panel."""

import json
from copy import deepcopy

from planning.long_horizon.protocol import FOLDER, read_protocol

from .contracts import digest_obj

SCREEN = dict(
    id="a8714036f869cce692f678b92",
    sha256="7839d53c82b0f742b17ba6efc023ac13004f4b89fbe5f4951d8862f756ae0a02",
)
NOISE = dict(
    id="aa2aa65c61becfe5576d78dd4",
    sha256="751352b82b0574c441da7afd8b853f05cb5f07d055d9f73af3a70ae09173d179",
)


def register_evaluation(register, template):
    protocol = read_protocol()

    def add(name, panel, replicate=0, *, pin=None, lock=None, source=None):
        study = deepcopy(template["options"]["study"])
        settings = dict(
            protocol=protocol,
            panel=panel,
            replicate=replicate,
            pin=pin,
            freeze=lock,
            source=source,
        )
        study["evaluation"] = settings
        study["experiment"].update(
            kind="study_panel", id=name, stage="evaluation", split=panel
        )
        if pin:
            study["experiment"]["lock"] = dict(actor=pin["actor"])
        requirement = {"sensor": "noise-actor", "screen": "decisions-actor"}.get(
            panel, "actor-model"
        )
        if panel == "confirmation" or (pin and "epoch" in pin):
            requirement = "milestone-index"
        games = protocol["panel_games"].get(panel, 30) * (7 if panel == "sensor" else 1)
        register(
            "nm-lh-" + name,
            "rl_eval",
            profile=template["profile_id"],
            workers=1,
            rss=1490,
            disk=320,
            seconds=1800,
            episodes=games,
            seed=protocol["panel_seed"].get(panel, 452923),
            resumable=panel != "screen",
            requires=requirement,
            study=study,
            strategy_job="panel",
        )

    for i in (1, 3, 4):
        add(f"stage-{i}", "stage", i - 1)
    add("screen", "screen", source=SCREEN)
    add("sensor", "sensor", source=NOISE)
    for kind, filename in (
        ("stage", "fresh_baselines.json"),
        ("confirmation", "confirmations.json"),
        ("test", "frozen_tests.json"),
    ):
        path = FOLDER / filename
        if not path.is_file():
            continue
        plan = json.loads(path.read_bytes())
        if (
            plan["protocol"] != digest_obj(protocol)
            or not plan["models"]
            or not plan["selection"]
        ):
            raise ValueError("incomplete locked selection")
        seen = set()
        for pin in plan["models"]:
            if (
                pin["name"] in seen
                or len(pin["sha256"]) != 64
                or kind == "confirmation"
                and "epoch" not in pin
                or kind == "stage"
                and "epoch" not in pin
                or "epoch" in pin
                and (
                    len(pin.get("state_sha256", "")) != 64
                    or kind != "confirmation"
                    and (pin["arm"] != "a" or pin["epoch"] != 0)
                )
            ):
                raise ValueError("duplicate or invalid frozen model")
            seen.add(pin["name"])
            add(
                kind + "-" + pin["name"],
                kind,
                pin.get("replicate", 0),
                pin=pin,
                lock=digest_obj(plan),
            )
