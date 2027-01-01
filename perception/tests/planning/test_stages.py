"""Stage-window regression tests on empty-board ledgers and the selected training path."""

import copy
from types import SimpleNamespace

import pytest

from planning.spatial.stages import (
    StageLedger,
    from_episode,
    labels,
    summarize,
    wall_separation,
    wm_geometry,
)


def chain(ledger, through, *, terminal=False, clear=False):
    """Perfect packing of 16-unit tokens. The last two tops optionally merge."""
    for t in range(1, through + 1):
        remaining = t
        k = 4
        events = []
        while remaining % 2 == 0 and (k < 10 or clear):
            events.append(
                dict(
                    input_type=k,
                    result_type=k + 1 if k < 10 else None,
                    result_id=t * 20 + k if k < 10 else None,
                    first=2 * t,
                    second=2 * t + 1,
                    tick=t * 20 + k,
                    points=(k + 1) * (k + 2) // 2,
                )
            )
            k += 1
            remaining //= 2
        ledger.step(4, events, live=not (terminal and t == through))
    return ledger.finish(seed=4, score=ledger.points, ended=terminal)


def test_birth_at_terminal_and_live_conversion_are_different():
    dead = chain(StageLedger(), 64, terminal=True)
    live = chain(StageLedger(), 64)
    short = chain(StageLedger(), 63, terminal=True)
    s = summarize([dead, live, short])
    assert dead["births"] == [64] and not dead["held"] and not dead["eligible"]
    assert s["birth_games"] == 2 and s["games"] == 3 and s["seeds"] == 1
    assert s["stages"]["W"] == dict(
        threshold=1024, through_last=2, eligible=1, held=1, rate=1.0, median_extra=0
    )
    assert s["stages"]["WM"]["rate"] is None
    first = next(labels(live))
    assert first["reached"] and first["sustained"] is None
    assert first["immediate"] and first["horizon"] == 16


def test_live_pair_transient_pair_terminal_clear_and_residual_mass():
    pair = chain(StageLedger(), 128)
    assert pair["held"]["WW"] == 128 and not pair["clears"]
    transient = chain(StageLedger(), 129, clear=True)
    assert transient["two_top_event"] == 128 and transient["clears"] == [128]
    assert "WW" not in transient["held"] and "WW" not in transient["eligible"]
    assert transient["live_mass"] == 2032 and transient["first_cycle_mass"] == 2048
    assert transient["total_mass"] == 2064
    last = chain(StageLedger(), 128, clear=True, terminal=True)
    s = summarize([transient, last])
    assert s["clear_games"] == 2 and s["first_clear_live"] == 1
    assert s["stages"]["WW"]["eligible"] == 0
    q = next(r for r in labels(last) if r["target"] == "clear")
    assert q["origin"] == "previous" and q["reached"] is False
    events = [
        r
        for r in labels(transient)
        if r["target"] == "WM" and r["origin"] == "previous"
    ]
    assert [r["reached"] for r in events] == [False, True, True]
    assert all(r["alive"] for r in events)


def test_horizon_censoring_and_failure_to_survive_are_not_interchangeable():
    cut = chain(StageLedger(), 97)
    dead = chain(StageLedger(), 97, terminal=True)

    def outcome(q):
        return next(
            r
            for r in labels(q)
            if r["origin"] == "previous" and r["target"] == "WM" and r["horizon"] == 64
        )

    assert outcome(dead)["reached"] and outcome(dead)["sustained"] is False
    assert outcome(cut)["reached"] and outcome(cut)["sustained"] is None
    assert next(r for r in labels(cut) if r["target"] == "WMP")["reached"] is None


def test_ledger_rejects_inventory_and_event_drift():
    with pytest.raises(ValueError, match="board"):
        StageLedger().step(0, [], live=True, observed=[0] * 11)
    event = dict(
        input_type=0, result_type=1, result_id=3, tick=1, first=1, second=2, points=1
    )
    ledger = StageLedger()
    ledger.step(0, [], live=True)
    with pytest.raises(ValueError, match="duplicate"):
        ledger.step(0, [event, dict(event, second=1, first=2)], live=True)
    ledger = StageLedger()
    ledger.step(1, [], live=False)
    with pytest.raises(ValueError, match="last decision"):
        ledger.step(0, [], live=True)


def test_sealed_events_and_public_observation_checks():
    entry = dict(
        game=dict(
            seed=9,
            drops=2,
            ticks=120,
            merges=1,
            termination_reason="tick_limit",
            simulator_reason=None,
            watermelon=False,
            number_removed=0,
            score=1,
        ),
        replay=dict(
            seed=9,
            tokens=[0, 0],
            actions=[21, 21],
            scores=[0, 1],
            hashes=["a", "b"],
            ticks=[60, 60],
            merges=[
                dict(
                    drop=2,
                    first=1,
                    second=2,
                    child=3,
                    kind=1,
                    clear=False,
                    tick=80,
                    points=1,
                )
            ],
        ),
    )
    assert from_episode(entry)["live_through"] == 2
    entry["game"]["termination_reason"] = "gameover"
    assert from_episode(entry)["live_through"] == 1
    faulty = copy.deepcopy(entry)
    faulty["replay"]["scores"][1] = 0
    with pytest.raises(ValueError, match="score"):
        from_episode(faulty)
    entry["replay"]["merges"][0]["child"] = None
    with pytest.raises(ValueError, match="sealed merge"):
        from_episode(entry)


def test_wm_wall_bound_is_symmetric_and_soft():
    p = SimpleNamespace(width=6.208, radii=[0.1] * 9 + [1.52, 1.78])
    assert wall_separation(6.208, 1.78, 1.52) == pytest.approx(1.56, abs=0.001)
    assert wall_separation(8, 1.78, 1.52) == 0
    a, b = dict(type=10, x=1.8, y=1.8), dict(type=9, x=4.6, y=2.6)
    left = wm_geometry([a, b], p)
    right = wm_geometry([dict(o, x=p.width - o["x"]) for o in (b, a)], p)
    assert left["watermelon_left"] != right["watermelon_left"]
    assert left["vertical_slack"] == right["vertical_slack"] < 0
    assert (
        left["surface_gap"] == pytest.approx(right["surface_gap"])
        and left["surface_gap"] < 0
    )


def test_selected_training_path_when_physics_matches():
    pytest.importorskip("merge_sim")
    import sys

    if sys.platform != "win32":
        pytest.skip("source trajectory is from the Windows Classic build")
    from planning.spatial.selected import case
    from planning.spatial.stage_replay import replay

    env, p, example = case()
    q = replay(env, p, example, hold=28)
    row = q["row"]
    assert list(row["eligible"].values()) == [185, 287, 327, 350, 355, 368]
    assert list(row["held"].values()) == [187, 297, 338, 351, 358]
    assert row["clears"] == [372] and row["births"] == [187, 372, 518]
    assert all(d["sustained"] for d in labels(row) if d["target"] == "clear")
    assert all(
        "seed" not in r["board"] and "actions" not in r["board"] for r in q["entries"]
    )
    assert next(r["wm"] for r in q["entries"] if "wm" in r)["vertical_slack"] < 0
    assert next(r for r in q["entries"] if r["drop"] == 338)["layout"]["under_n"] == 0


def test_old_wait_commands_and_independent_durations():
    pytest.importorskip("merge_sim")
    from planning.spatial.futures import new_world
    from planning.spatial.stage_archive import commands
    from planning.spatial.stage_replay import replay

    env, p = new_world()
    env.reset(1000)
    steps = [
        dict(drop_bin=80, hold_ticks=0),
        dict(wait_ticks=3),
        dict(wait_ticks=50),
        dict(drop_bin=81, hold_ticks=0),
    ]
    ticks = [env.step_classic_interval(**step)[-1]["physics_ticks"] for step in steps]
    original = dict(
        seed=1000,
        actions=[80, 512, 516, 81],
        durations=ticks,
        waits=[3, 50],
        score=env.score,
        drops=2,
    )
    record, waits = commands(original, "drop_wait")
    assert record["actions"] == [80, 81] and waits == [[3, 50], []]
    assert replay(env, p, record, hold=0, waits=waits)["row"]["live_through"] == 2
    with pytest.raises(ValueError, match="interval_ticks"):
        replay(
            env,
            p,
            dict(record, interval_ticks=[ticks[0] - 1, 4, *ticks[2:]]),
            hold=0,
            waits=waits,
        )
    for mode, actions in (
        ("fixed_drop", [80, 512]),
        ("drop_wait", [512]),
        ("drop_wait", [80, 512, 513, 514]),
        ("drop_wait", [80, 517]),
    ):
        with pytest.raises(ValueError, match="illegal archived wait"):
            commands(dict(actions=actions), mode)
    with pytest.raises(ValueError, match="ordinary validation"):
        commands(dict(original, split="test_locked"), "drop_wait")


def test_supported_history_registration_and_duplicate_trajectory():
    from experiment_runtime.contracts import Selection, digest_obj
    from experiment_runtime.profiles import RECIPES, plan
    from planning.spatial.stage_archive import highlights

    for key in ["nm-spatial-stages-pilot", "nm-spatial-stages-history"]:
        req = plan(
            Selection(config_id=key, idempotency_key="stage-verify"),
            "cli",
            "a" * 40,
            "jtrial",
        )
        refs = RECIPES[key]["options"]["study"]["archive"]["refs"]
        assert not req.resources.gpu_slots and req.resources.cpu_workers == 1
        assert not any("test" in q["config"] for q in refs)
        assert len({q["id"] for q in refs}) == len(refs)
        assert req.limits.max_episodes == sum(q["n"] for q in refs) + (
            77 if key.endswith("pilot") else 0
        )
    row = dict(actions=[12, 24], first_step=2, last_step=3, top_tier=True)
    game = dict(row, sha256=digest_obj(row))
    d = dict(
        job="job",
        source="on-policy",
        format="ppo-training-games-v1",
        action_mode="sample",
        identity=dict(spec=dict(actions=512, hold_ticks=16)),
        games=dict(best_top=game, peak=game),
    )
    assert len(highlights(d, "job")) == 1
    assert set(highlights(d, "job")[0]["selection"]) == {"best_top", "peak"}
    game["actions"][0] = 7
    with pytest.raises(ValueError, match="corrupt"):
        highlights(d, "job")


def test_under_union_and_route_are_reflection_invariant():
    from planning.spatial.supports import layout

    balls = [
        dict(id=i, r=r, x=x, y=y, k=k)
        for i, (r, x, y, k) in enumerate(
            [
                (1.78, 1.78, 2, 10),
                (1.52, 4.5, 3.6, 9),
                (0.23, 3.2, 0.3, 0),
                (1.25, 2.3, 5.5, 8),
            ]
        )
    ]
    left, ids = layout(balls, 6.208)
    right, mirror = layout([dict(p, x=6.208 - p["x"]) for p in balls[::-1]], 6.208)
    assert ids == mirror == {(2, 0)}
    assert left["nearer"] == right["nearer"] == "W"
    assert left["under_n"] == right["under_n"] == left["under_mass"] == 1
    assert layout([*balls[:-1], dict(balls[-1], x=4.9)], 6.208)[0]["nearer"] == "M"
    assert left["below"]["9"][0]["area"] == "wall"
    assert left["below"]["10"][0]["area"] == "corner"
