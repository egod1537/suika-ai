import pytest

from planning.comparison import decision


def case(config="actor-promotion-observable", **kw):
    return (
        dict(
            config=config,
            profile="test",
            suite="promotion",
            model_sha256="one",
            decision_p95_ms=1.0,
            errors=0,
            illegal=0,
            truncated=0,
            terminal=100,
            mask="observable",
            action_mode="argmax",
            mcts_calls=0,
            score_mean=480.0,
            score_median=480.0,
        )
        | kw
    )


def test_independent_proposal_gate():
    a = case()
    b = case(model_sha256="two", score_mean=490.0)
    assert decision([a, b], "policy")[0] is b
    assert decision([a, b | dict(illegal=1)], "policy")[0] is a
    assert decision([a, b | dict(decision_p95_ms=40.1)], "policy")[0] is a
    with pytest.raises(ValueError):
        decision([a, b | dict(suite="validation")], "policy")
    with pytest.raises(ValueError):
        decision([a, a], "policy")
    with pytest.raises(ValueError):
        decision([a, b | dict(mcts_calls=1)], "policy")


def test_search_shares_budget_and_keeps_incumbent_if_uncertain():
    a = case(
        "validate-mcts",
        suite="validation",
        budget=16,
        width=8,
        simulations=1600,
        decisions=100,
    )
    b = a | dict(
        config="expert-both-validation",
        group="neural search",
        score_mean=490,
        paired=dict(pairs=100, ci95=[-1.0, 21.0]),
    )
    assert decision([a, b], "search")[0] is a
    b["paired"]["ci95"] = [1.0, 19.0]
    assert decision([a, b], "search")[0] is b
    assert decision([a, b | dict(score_median=478)], "search")[0] is a
    with pytest.raises(ValueError):
        decision([a, b | dict(simulations=3200)], "search")
