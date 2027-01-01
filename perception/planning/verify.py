"""Measured simulator contracts. No rendering or policy access to hidden fields."""

import time
from dataclasses import asdict

import numpy as np

from .search import Options, search
from .state import (
    CONFIG,
    Profile,
    environment,
    same,
    seed_for,
    step,
    validate_observation,
)


def verify(c):
    from merge_sim import BatchSimulator, Snapshot, build_info

    env = environment()
    p = Profile.of(env)
    obs, _ = env.reset(c.req.seed)
    player = environment()
    checks = 120
    timings = {"exact": [], "fast": []}
    snapshot_bytes = []
    tick_counts = []
    matched = 0
    turn = 0
    for i in range(checks):
        if env.is_finished() or i % 18 == 0:
            obs, _ = env.reset(seed_for("probe", i))
            turn = 0
        validate_observation(obs, p)
        assert not env.decision_active() and env.can_drop()
        assert np.array_equal(obs["action_mask"], env.legal_actions())
        initial = env.state_hash()
        a = seed_for("action", i) % p.actions
        frames = []
        for mode in timings:
            snap = env.snapshot(mode)
            assert snap.mode == mode
            t = time.perf_counter()
            player.restore(snap)
            timings[mode].append((time.perf_counter() - t) * 1000)
            assert initial == player.state_hash() and same(obs, player.observe())
            before = player.observe()
            player.reseed_future(seed_for("future", i))
            assert same(before, player.observe())
            result = step(player, a)
            frames.append((result[1:], player.state_hash()))
            if mode == "fast":
                serialized = snap.to_bytes()
                snapshot_bytes.append(len(serialized))
                player.restore(Snapshot.from_bytes(serialized))
                assert player.state_hash() == initial
                player.reseed_future(seed_for("future", i))
                player.begin_decision(a)
                assert (
                    not player.can_drop()
                    and player.decision_active()
                    and not player.legal_actions().any()
                )
                while player.decision_active():
                    player.tick()
                assert player.state_hash() == frames[0][1]
        if frames[0] != frames[1]:
            raise AssertionError("fast diverged")
        matched += 1
        assert initial == env.state_hash()
        prev = int(env.score)
        obs, r, terminal, truncated, info = step(env, a)
        turn += 1
        assert (
            info["turn"] == turn
            and r == env.score - prev
            and info["score"] == env.score
        )
        assert env.is_finished() == (terminal or truncated)
        tick_counts.append(info["physics_ticks"])
        c.progress("snapshot", i + 1, checks, "states")
    before, _ = env.reset(21)
    snap = env.snapshot("fast")
    counts = np.zeros(p.S, dtype=int)
    for i in range(2048):
        player.restore(snap)
        player.reseed_future(seed_for("probability", i))
        ob, *_ = step(player, i % p.actions)
        assert ob["global"][: p.S].argmax() == before["global"][p.S : 2 * p.S].argmax()
        counts[ob["global"][p.S : 2 * p.S].argmax()] += 1
    observed = counts / counts.sum()
    delta = float(max(abs(observed - p.spawn)))
    assert delta < 0.05
    hidden = env.clone("fast")
    hidden.reseed_future(8234546)
    r1 = search(env, p, Options(simulations=32, width=8), 23)
    r2 = search(hidden, p, Options(simulations=32, width=8), 23)
    for k in ("visits", "total", "square", "outcomes"):
        assert r1[k] == r2[k]
    batch = BatchSimulator(2, str(CONFIG), workers=1)
    batch.reset([21, 21])
    batch.step([0, 1])
    assert len(set(batch.state_hashes())) == 2
    return dict(
        profile=asdict(p),
        schema=env.schema(),
        build=build_info(),
        states=checks,
        exact_fast_matches=matched,
        hidden_rng_invariant=True,
        observed=observed.tolist(),
        draws=int(counts.sum()),
        max_probability_delta=delta,
        restore_ms={k: np.percentile(v, [50, 95]).tolist() for k, v in timings.items()},
        snapshot_bytes=float(np.mean(snapshot_bytes)),
        ticks=np.percentile(tick_counts, [50, 95]).tolist(),
        batch_clone=hasattr(batch, "clone"),
        batch_tick=hasattr(batch, "tick"),
    )
