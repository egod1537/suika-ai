"""Reconstruct rejected observations and re-run the isolated reader on those four frames."""

from time import perf_counter

from experiment_runtime.worker import read
from perception.adapters.web import browser
from perception.data.schemas import write_json

from .isolated import camera
from .web_closed import apply, predict, window


def replay(view, commands, tick):
    if not commands or commands[0]["tick"] != 0 or not 6 <= tick <= 500000:
        raise ValueError("no complete observation window")
    now = 0
    for cmd in commands:
        if cmd["tick"] < now or cmd["tick"] > tick - 6:
            raise ValueError("non-monotonic trace")
        if cmd["tick"] > now:
            view.advance(cmd["tick"] - now)
            now = cmd["tick"]
        apply(view, cmd["position"])
        if (
            view.session.action != cmd["action"]
            or view.env.state_hash() != cmd["after"]
        ):
            raise ValueError("browser replay mismatch")
    if tick - 6 > now:
        view.advance(tick - 6 - now)


def audit(c):
    start = perf_counter()
    trace = read(c.input("dataset"))
    if trace["format"] != "web-actions-v1":
        raise ValueError("browser trace required")
    cases = [
        (i, row)
        for i, row in enumerate(trace["episodes"])
        if row["error"] and not row["terminal"]
    ]
    if not 0 < len(cases) <= 20:
        raise ValueError("expected rejected turns")
    results = []
    with browser() as view, camera(c, c.input("checkpoint"), "cpu") as client:
        for i, (index, row) in enumerate(cases):
            if c.stopping():
                raise InterruptedError
            c.progress("recheck", i, len(cases), "episodes", force=True)
            view.reset(row["seed"])
            tick = row["game_ticks"]
            replay(view, row["commands"], tick)
            response = predict(client, *window(client, view, tick - 6, advance=True))
            state = view.env.frame_state()
            if view.env.state_hash() != row["final_hash"] or not state["can_drop"]:
                raise ValueError("invalid rejection case")
            ui = response["predicted_ui"]
            results.append(
                dict(
                    index=index,
                    score=row["score"],
                    turn=row["length"],
                    ready=response["proposal"]["policy_ready"],
                    next_correct=ui["next_type"] == state["next_token"],
                    current_correct=ui["current_type"] == state["current_token"],
                    score_correct=ui["score"] == state["score"],
                    reason=response["proposal"]["rejection_reason"],
                )
            )
    write_json(c.path / "rejections.json", results)
    c.output("web-recheck", "rejections.json")
    return dict(
        cases=len(results),
        seconds=perf_counter() - start,
        **{
            k: sum(x[k] for x in results)
            for k in ("ready", "next_correct", "current_correct", "score_correct")
        },
    )
