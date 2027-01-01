import pytest

from planning.long_horizon import stage_gate as sg
from planning.long_horizon.panels import cycle_support


def games(values):
    return [
        dict(
            seed=i,
            score=v,
            drops=20,
            ticks=940,
            watermelon=False,
            number_removed=0,
            termination_reason="gameover",
            illegal=0,
        )
        for i, v in enumerate(values)
    ]


def stage(arm="a", scores=(100, 100, 100)):
    rows = []
    fixed = {}
    for epoch, score in zip(sg.PROTOCOL["stage_epochs"], scores):
        rows.append(
            dict(
                epoch=epoch,
                added_decisions=epoch * 2048,
                gate="plateau_uncertain",
                elapsed_s=epoch * 1.9,
            )
        )
        fixed[epoch] = games([score] * 20)
    return dict(
        job="run",
        arm=arm,
        train_seed=1,
        phase=len(rows),
        rows=rows,
        panels=fixed,
        contract="profile",
        cost=[dict(reasons=["completed"], killed=False)],
    )


def validate(arm="a", scores=(100, 100, 100), fresh=None, events=(), kl=(0.001,)):
    r = stage(arm, scores)
    epochs = [dict(kl=k, loss=0.5, grad_norm=1.0, errors=0, invalid=0) for k in kl]
    key = sg.policy_tag(arm, r["phase"])
    panels = {key: {1: games([100] * 50 if fresh is None else fresh)}}
    if arm in ("a", "b"):
        panels["s0"] = {1: games([100] * 50)}
    return sg.assess(r, epochs, panels, events)


def test_bound_relative_to_paired_denominator_preserves_streams():
    base = games([100, 200, 500] * 20)
    new = games([110, 220, 550] * 20)
    result = sg.paired_gain(base, new[::-1])
    assert result["relative_ci"] == pytest.approx([0.1, 0.1])
    assert sg.paired_gain(games([0] * 50), games([1] * 50))["upper_relative"] is None
    with pytest.raises(ValueError, match="unpaired"):
        sg.paired_gain(base, new[1:])


def test_stagnation_requires_consecutive_stages_and_narrow_independent_gain():
    assert validate()["state"] == "stagnant"
    assert validate(fresh=[50, 150] * 25)["state"] == "plateau_uncertain"
    assert validate("c")["state"] == "plateau_uncertain"
    assert validate("d")["s0_comparison"] is None
    assert validate(scores=(100, 95, 120))["state"] == "learning"
    assert validate(scores=(100, 130, 130))["state"] == "plateau_uncertain"
    assert (
        validate(events=[dict(status="needs_fresh")])["state"]
        == "breakthrough_candidate"
    )


def test_safety_scan_includes_optimization_between_validation_checkpoints():
    row = validate(kl=[0.01, 0.10, 0.13, 0.09, 0.001])
    assert row["state"] == "unstable" and row["diagnostics"]["max_kl_streak"] == 3
    assert sg.recommendation([row, validate("c")]) == "safety_hold"
    assert sg.recommendation([validate()]) == "stop_stagnant"
    assert (
        sg.recommendation([validate("c"), validate()]) == "paired_extension_if_budgeted"
    )
    assert (
        sg.recommendation([validate(events=[dict(status="needs_fresh")])])
        == "review_confirmation_allocation"
    )
    full = validate("c", scores=(100, 100, 101, 140))
    assert sg.recommendation([full]) == "at_cap"
    assert sg.frequency([row, full])["confirmed"] == 0
    assert sg.frequency([row, full])["ci"][1] > 0


def test_repeat_clear_support_does_not_discard_unsuccessful_and_censored_games():
    a = {s: games([1] * 10) for s in range(3)}
    b = {s: games([2] * 10) for s in range(3)}
    assert not cycle_support(a, b)["supported"]
    b[0][1]["termination_reason"] = "tick_limit"
    b[0][0]["number_removed"] = 2
    assert not cycle_support(a, b)["supported"]
    b[1][3]["number_removed"] = 3
    stats = cycle_support(a, b)
    assert stats["supported"] and stats["repeated"]["delta"] == pytest.approx(2 / 30)
    assert stats["positive_repeat_seeds"] == 2
    for r in a[2]:
        r["number_removed"] = 1
    assert not cycle_support(a, b)["supported"]
