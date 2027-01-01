import copy

import pytest

from experiment_runtime.studies import matrix, resolve
from perception.adapters.web import CLASSIC
from planning.state import Profile, seed_for
from planning.web_audit import cohort, replay, summarize


def config():
    return resolve(matrix(), "web-audit", "benchmark")


def test_paired_browser_blocks_keep_order_and_split():
    cfg = config()["experiment"]
    trace = dict(
        format="web-actions-v1",
        suite="web-validation",
        episodes=[
            dict(seed=seed_for("game", "web-validation", 28131, i))
            for i in range(20, 40)
        ],
    )
    start, rows = cohort(trace, cfg)
    assert start == 20 and len(rows) == 20
    with pytest.raises(ValueError, match="cohort"):
        cohort(dict(trace, suite="web-test"), cfg)
    trace["episodes"].reverse()
    with pytest.raises(ValueError, match="order"):
        cohort(trace, cfg)


def test_no_failed_episode_is_reclassified():
    missing = dict(
        status="observation_failure", intervals=[27], timing={"extra_score": 6}
    )
    summary = summarize([missing], 16)
    assert summary["failures"] == 1
    assert summary["hold_median"] is None and summary["extra_points"] == 0
    complete = dict(
        status="gameover",
        first_xy=[0.5, 0.5],
        removed=1,
        intervals=[15, 16, 25],
        timing={"extra_score": 21, "extra_merges": 1},
    )
    summary = summarize([complete, missing], 16)
    assert summary["windows"] == 3 and summary["hold_median"] == 16
    assert summary["extra_points"] == 21 and summary["removals"] == 1
    assert summary["hold_over"] == 1 and summary["hold_exact"] == 1


def test_recorded_positions_replay_both_roundings_without_new_bins():
    import struct

    Simulator = pytest.importorskip("merge_sim").Simulator
    env, witness = (Simulator(CLASSIC, debug_events=True) for _ in range(2))
    lo, hi = env.action_position(0), env.action_position(511)
    distinct = 0
    for a in range(512):
        native = env.action_position(a)
        x = lo + (hi - lo) * (a / 511)
        distinct += struct.pack("f", native) != struct.pack("f", x)
        env.reset(a)
        witness.reset(a)
        before = env.state_hash()
        # Even positions inside the old action tolerance must match a real mapping.
        for invalid in (float("nan"), float("inf"), native + 1.8e-6):
            with pytest.raises(ValueError, match="position"):
                env.replay_classic_drop(a, invalid)
            assert env.state_hash() == before
        _, _, _, _, info = env.replay_classic_drop(a, x)
        witness.begin_desktop_decision_at_position(a, x)
        while not witness.can_drop() and not witness.is_finished():
            witness.tick()
        assert witness.state_hash() == env.state_hash()
        assert info["total_physics_ticks"] == witness.frame_state()["total_ticks"]
        witness.reset(a)
        env.reset(a)
        witness.step_classic_interval(drop_bin=a)
        env.replay_classic_drop(a, native)
        assert witness.state_hash() == env.state_hash()
    assert distinct > 0


@pytest.mark.parametrize("web", [True, False])
def test_whole_browser_game_hash_and_open_turn_accounting(web):
    Simulator = pytest.importorskip("merge_sim").Simulator
    env, witness = (Simulator(CLASSIC, debug_events=True) for _ in range(2))
    p = Profile.of(env, CLASSIC, classic=True)
    cfg = config()["env"]
    seed = seed_for("game", "web-validation", 28131, 0)
    env.reset(seed)
    cmds = []
    pauses = []
    while not env.is_finished() and len(cmds) < 200:
        now = env.frame_state()["total_ticks"]
        a = 437 if web else 228
        lo, hi = env.action_position(0), env.action_position(511)
        x = lo + (hi - lo) * (a / 511) if web else env.action_position(a)
        env.begin_desktop_decision_at_position(a, x)
        cmds.append(dict(action=a, position=x, tick=now, after=env.state_hash()))
        while not env.is_finished() and not env.can_drop():
            env.tick()
        pauses.append([16, 22, 70][len(cmds) % 3])
        for _ in range(pauses[-1]):
            if env.is_finished():
                break
            env.tick()
    assert env.is_finished()
    row = dict(
        seed=seed,
        score=env.score,
        length=len(cmds),
        commands=cmds,
        terminal=True,
        game_ticks=env.frame_state()["total_ticks"],
        final_hash=env.state_hash(),
        error=False,
    )

    def audit(data):
        return replay(0, data, "example", cfg, env, witness, p, lambda: False)

    result = audit(row)
    assert result["status"] == "gameover"
    assert result["intervals"] == pauses[:-1]
    assert result["timing"]["extra_ticks"] >= 54
    assert result["score"] == sum(r["score_delta"] for r in result["cycles"])
    assert result["merges"] > 0
    edited = copy.deepcopy(row)
    edited["commands"][1]["after"] = "changed"
    with pytest.raises(ValueError, match="hash"):
        audit(edited)
    with pytest.raises(ValueError, match="final"):
        audit(dict(row, score=row["score"] + 1))
    with pytest.raises(InterruptedError):
        replay(0, row, "example", cfg, env, witness, p, lambda: True)
