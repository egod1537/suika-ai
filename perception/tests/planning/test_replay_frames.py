"""Film footage must follow the engine's real score ledger and timestep."""

import gzip
import json
from copy import deepcopy

import pytest

from planning.spatial.futures import new_world, step
from planning.spatial.replay_frames import capture, interval, load, verify, write
from planning.state import seed_for


def test_native_interval_frames_do_not_advance_simulation_twice():
    ref, _ = new_world()
    w, _ = new_world()
    ref.reset(841)
    w.reset(841)
    for a in (0, 511, 204, 2, 1, 340, 400):
        expected = step(ref, a)[-1]
        assert sum(1 for _ in interval(w, a, 16)) == expected["physics_ticks"]
        assert w.state_hash() == ref.state_hash()


def test_local_completed_history_serialization_and_guard(tmp_path):
    ref, _ = new_world()
    seed = seed_for("spatial-search-game-v1", 12)
    ref.reset(seed)
    actions = []
    tokens = []
    while not ref.is_finished() and len(actions) < 300:
        tokens.append(ref.frame_state()["current_token"])
        actions.append(255)
        step(ref, actions[-1])
    assert ref.is_terminated()
    src = dict(
        seed=seed,
        actions=actions,
        score=ref.score,
        tokens=tokens,
        drops=len(actions),
        episode=12,
        arm="m0",
        terminal=True,
        censored=False,
        ticks=ref.frame_state()["total_ticks"],
        clears=0,
    )
    path = tmp_path / "source.json"
    path.write_text(json.dumps(src))
    q = capture("search", path)
    assert q["ticks"] == src["ticks"] and q["frames"][-1]["score"] == src["score"]
    assert "seed" not in q and q["frames"][-1]["ended"]
    out = tmp_path / "film.json.gz"
    write(out, q)
    copy = load(out)
    assert copy["events"] == q["events"]
    bad = deepcopy(copy)
    bad["frames"][2]["score"] += 1
    with pytest.raises(ValueError, match="tick"):
        verify(bad)
    bad = deepcopy(copy)
    del bad["frames"][1]
    with pytest.raises(ValueError, match="journal"):
        verify(bad)
    changed = json.loads(gzip.decompress(out.read_bytes()))
    changed["data"]["score"] += 2
    out.write_bytes(gzip.compress(json.dumps(changed).encode()))
    with pytest.raises(ValueError, match="changed"):
        load(out)
    src["score"] += 10
    path.write_text(json.dumps(src))
    with pytest.raises(ValueError, match="ending"):
        capture("search", path)
