"""Resolve the selected architecture from a versioned study without changing V1."""

from dataclasses import asdict

from .policy import V2, WEB_FEATURES, StudySpec
from .rollout import spec_for


def policy_for(study):
    model = study["model"]
    env = study["env"]
    if (
        model["encoder"] == "existing"
        and model["head"] in WEB_FEATURES
        and model["feature_set"] == "F1"
        and model["strategy"] == "S0"
        and model["auxiliary"] == "H0"
        and model.get("value_context", "pooled") == "pooled"
        and env["hold_mode"] == "fixed_drop"
        and env["fixed_hold_ticks"] == 16
    ):
        return spec_for(model["head"])
    base = asdict(spec_for("surface"))
    waits = tuple(env["wait_ticks"]) if env["hold_mode"] == "drop_wait" else ()
    base.update(
        version=V2,
        actions=512 + len(waits),
        wait_ticks=waits,
        max_waits=env["max_consecutive_waits"],
        danger_line=env["danger_line"],
        hold_ticks=0 if waits else env["fixed_hold_ticks"],
    )
    if model["encoder"] != "existing":
        base["hidden"] = model["d_model"]
    base.pop("head")
    return StudySpec(
        **base,
        value_context=model.get("value_context", "pooled"),
        **{
            k: model[k]
            for k in (
                "head",
                "encoder",
                "feature_set",
                "strategy",
                "auxiliary",
                "heads",
                "layers",
                "ffn",
                "knn",
                "query_chunk",
                "contact_gap",
            )
        },
    )
