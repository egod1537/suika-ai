"""Explicit class vocabulary mapping after independent evaluation of a source profile."""

from copy import deepcopy

from ..contracts import SCHEMA


def remap_observation(obs, source, destination, mapping):
    if obs["schema_version"] != SCHEMA or obs["profile_id"] != source.profile_id:
        raise ValueError("source schema mismatch")
    # World velocities and relative radii require the same calibrated world geometry.
    if (source.width, source.height, source.hz) != (
        destination.width,
        destination.height,
        destination.hz,
    ):
        raise ValueError("a separately calibrated world transform is required")
    if any(
        k not in source.type_ids or v not in destination.type_ids
        for k, v in mapping.items()
    ):
        raise ValueError("invalid class map")
    mapped = deepcopy(obs)
    mapped["profile_id"] = destination.profile_id
    mapped["validity"].update(source_profile_id=source.profile_id, policy_ready=False)
    for obj in mapped["objects"]:
        if obj["type_id"] not in mapping:
            raise ValueError("unmapped observed type")
        obj["type_id"] = mapping[obj["type_id"]]
        if not destination.rotation_visible:
            obj.update(omega=None, omega_valid=False)
    for key in ("current_type", "next_type"):
        k = mapping.get(mapped["global"].get(key))
        mapped["global"][key] = k if k in range(destination.spawnable) else None
    for key in ("cooldown_estimate_ticks", "danger_timer_estimate_ticks", "can_drop"):
        mapped["global"][key] = None
    mapped["validity"]["global_valid"] = {
        k: v is not None for k, v in mapped["global"].items()
    }
    return mapped
