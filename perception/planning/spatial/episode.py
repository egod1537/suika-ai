"""Instrumented public-policy evaluation. No clone or planning call occurs on this path."""

import time
from collections import Counter

import numpy as np

from planning.cycles import event_key, is_double
from planning.intervals import components, legal_mask
from planning.state import seed_for
from planning.study_eval import decision

from .batch import extract
from .config import NAMES, StrategyConfig
from .diagnostics import from_rows, overlay, residual
from .futures import new_world
from .observation import from_public
from .reward import delta


class Lineage:
    """One key per physical merge. Only the currently live child IDs survive."""

    def __init__(self, profile):
        self.p = profile
        self.depth = {}
        self.seen = set()
        self.longest = self.same_drop = self.cross_drop = 0

    def record(self, info, drop):
        rows = []
        for event in info["merge_events"]:
            key = event_key(event)
            if key in self.seen:
                continue
            self.seen.add(key)
            parents = [
                self.depth.pop(event[k], (0, None, None)) for k in ("first", "second")
            ]
            links = [v[2] for v in parents if v[2] is not None]
            identifier = "-".join(map(str, key))
            depth = 1 + max(v[0] for v in parents)
            if event["result_id"] is not None:
                self.depth[event["result_id"]] = (depth, drop, identifier)
            self.longest = max(self.longest, depth)
            self.same_drop += int(any(v[1] == drop for v in parents))
            self.cross_drop += int(
                any(v[1] is not None and v[1] != drop for v in parents)
            )
            rows.append(
                dict(
                    id=identifier,
                    parents=links,
                    depth=depth,
                    drop=drop,
                    tick=event["tick"],
                    first=event["first"],
                    second=event["second"],
                    child=event["result_id"],
                    kind=event["result_type"],
                    points=event["points"],
                    x=event["x"],
                    y=event["y"],
                    clear=is_double(event, self.p),
                )
            )
        return rows


def cycle(
    cycle_id,
    begin,
    end,
    status,
    safety,
    *,
    event=None,
    before=None,
    after=None,
    board=None,
    next_board=None,
):
    drop, tick, score = begin
    finish, at, total = end
    result = dict(
        cycle_id=cycle_id,
        start_drop=drop,
        end_drop=finish,
        drops=finish - drop,
        start_tick=tick,
        end_tick=at,
        ticks=at - tick,
        score_delta=total - score,
        status=status,
        highest_pair_event=event["id"] if event else None,
        highest_pair_stage=event["kind"] if event else None,
        parents=event["parents"] if event else [],
        before_snapshot=before,
        after_snapshot=after,
        min_safety=min(safety),
        max_safety=max(safety),
    )
    for prefix, geometry in (("residual", board), ("next", next_board)):
        for key in ("occupancy", "height", "open_width", "trap_ratio", "margin"):
            result[prefix + "_" + key] = geometry[key] if geometry else None
    return result


def play(
    actor,
    study,
    game_seed,
    episode,
    *,
    pulse=lambda *_: None,
    noise=None,
    debug=False,
    deadline=None,
):
    env, p = new_world()
    ob, _ = env.reset(game_seed)
    before_hash = env.state_hash()
    env_cfg = study["env"]
    if (
        env_cfg["hold_mode"] != "fixed_drop"
        or actor.spec.actions != 512
        or p.hz != env_cfg["hz"]
    ):
        raise ValueError("frozen comparison requires the fixed-drop actor")
    options = study["spatial"]
    settings = StrategyConfig.from_dict(options["config"])
    if settings.signature != options["config_hash"]:
        raise ValueError("unknown reward config")
    ppo = study["ppo"]
    scale = (
        settings.potential_scale
        if options["reward_mode"] in ("potential", "strategy_only")
        else 0.0
    )
    weights = np.array(settings.weights)
    danger = env_cfg["danger_line"]
    origin = time.perf_counter()
    if noise:
        noise.reset(seed_for("spatial-sensor", game_seed))
    values = extract(ob, p, danger, settings)[0]
    initial = float(values @ weights)
    base = shape = discounted = 0.0
    factor = 1.0
    reason = None
    decisions = []
    events = []
    cycles = []
    high = -1
    first_high = first_clear = first_large = first_corner = None
    min_margin = 1.0
    first_corner_position = None
    start = (0, 0, 0)
    safe = [float(values[-1])]
    trace = Lineage(p)
    overlays = []
    tokens = []
    actions = []
    durations = []
    scores = []
    hashes = []
    latency = []
    score = drops = ticks = illegal = 0
    features = np.zeros(6)
    timed = np.zeros(6)
    phases = Counter()
    raw_at = {}
    core_reason = None
    limit = env_cfg["max_time_per_episode_s"]
    while reason is None:
        pulse(drops)
        if (
            time.perf_counter() - origin >= limit
            or deadline
            and time.monotonic() > deadline
        ):
            reason = "evaluation_budget"
            break
        current = int(ob["global"][: p.S].argmax())
        latest = env.state_hash()
        # All outcome state, including private event IDs, stays on the logger side.
        batch = {k: np.expand_dims(v, 0) for k, v in ob.items()}
        t = time.perf_counter()
        try:
            action = int(decision(actor, batch, noise=noise)[0])
        except (ValueError, FloatingPointError) as exc:
            if noise is None:
                raise
            core_reason = type(exc).__name__
            reason = "observation_failure"
            break
        ms = (time.perf_counter() - t) * 1000.0
        mask = legal_mask(ob["action_mask"], env_cfg, drops, 0)
        if not 0 <= action < p.actions or not mask[action] or not env.can_drop():
            reason = "error"
            illegal += 1
            break
        x = env.action_position(action)
        nxt, r, term, trunc, info = env.step_classic_interval(
            drop_bin=action, hold_ticks=env_cfg["fixed_hold_ticks"]
        )
        if info["error"]:
            reason = "error"
            core_reason = str(info["termination_reason"])
            break
        elapsed = info["physics_ticks"]
        if (
            ticks + elapsed != info["total_physics_ticks"]
            or score + r != info["score"]
            or drops + 1 != info["turn"]
        ):
            raise ValueError("score or tick accounting drift")
        tokens.append(current)
        latency.append(ms)
        actions.append(action)
        durations.append(elapsed)
        hashes.append(latest)
        drops += 1
        ticks += elapsed
        score += int(r)
        scores.append(score)
        if drops in study["design"]["protocol"]["fixed_drop_horizons"]:
            raw_at[drops] = score
        if term or trunc:
            core_reason = str(info["termination_reason"])
        if term:
            reason = "gameover"
        elif trunc or drops >= env_cfg["max_drops"]:
            reason = "drop_limit"
        elif ticks >= env_cfg["tick_limit_eval"]:
            reason = "tick_limit"
        elif drops >= env_cfg["decision_limit_eval"]:
            reason = "decision_limit"
        learning = components(info, int(r), p, study, terminal=term)
        next_values = extract(nxt, p, danger, settings)[0]
        v0, v1 = float(values @ weights), float(next_values @ weights)
        discount = ppo["gamma"] ** learning["duration"]
        correction = float(
            delta(v0, v1, term, learning["duration"], ppo["gamma"], scale)
        )
        normalized = learning["reward"] / ppo["reward_scale"]
        reward = (
            0 if options["reward_mode"] == "strategy_only" else normalized
        ) + correction
        base += normalized
        shape += correction
        discounted += factor * correction
        factor *= discount
        features += values
        timed += values * elapsed
        safe.append(float(next_values[-1]))
        objs = nxt["objects"][nxt["object_mask"]]
        kinds = objs[:, 4:].argmax(1)
        if len(objs):
            top = (objs[:, 1] * p.height + np.array(p.radii)[kinds]).max()
            min_margin = min(min_margin, float((danger - top) / danger))
        local = trace.record(info, drops)
        cid = len(cycles)
        running = score - int(r)
        for event in local:
            running += event["points"]
            kind = event["kind"]
            if kind is not None:
                high = max(high, kind)
                if first_high is None and kind == p.K - 1:
                    first_high = drops
                if first_large is None and kind >= p.K - 3:
                    first_large = [event["x"] / p.width, event["y"] / danger]
                if kind >= p.K - 3 and first_corner is None:
                    a, b = event["x"], event["y"]
                    radius = p.radii[kind]
                    if (
                        min(a, p.width - a) - radius <= 0.12 * p.width
                        and b - radius <= 0.18 * danger
                    ):
                        first_corner_position = [a / p.width, b / danger]
                        first_corner = drops
            elif event["clear"]:
                event["kind"] = p.K - 1
                if first_clear is None:
                    first_clear = drops
                boards = [
                    entry
                    for entry in info["removal_boards"]
                    if entry["tick"] == event["tick"]
                ]
                if not boards:
                    raise ValueError("removal board missing")
                # The engine may report several same-tick events on a single residual board.
                actual = from_rows(
                    [(None, int(k), a, b) for a, b, k in boards[-1]["objects"]],
                    tick=event["tick"],
                )
                post = from_public(nxt, p, danger, tick=ticks)
                cycles.append(
                    cycle(
                        len(cycles),
                        start,
                        (drops, event["tick"], running),
                        "clear",
                        safe,
                        event=event,
                        board=residual(actual),
                        next_board=residual(post),
                        before=latest,
                        after=env.state_hash(),
                    )
                )
                start = (drops, event["tick"], running)
                safe = [float(next_values[-1])]
        if running != score:
            raise ValueError("duplicate merge or score mismatch")
        events.extend(local)
        if first_high is not None:
            phases["post_top"] += 1
        keep = (
            drops <= 2048
            or reason is not None
            or learning["removals"]
            or drops % settings.diagnostic_log_interval_decisions == 0
        )
        if keep:
            row = dict(
                episode_id=episode,
                cycle_id=cid,
                decision_id=drops,
                drop_id=drops,
                tick=ticks,
                elapsed_ticks=elapsed,
                raw_score_delta=int(r),
                raw_score_total=score,
                base_reward_norm=normalized,
                potential_before=v0 * scale,
                potential_after=0.0 if term else v1 * scale,
                discount=discount,
                shaping_delta=correction,
                policy_reward=reward,
                terminated=bool(term),
                truncated=bool(reason and not term),
                termination_reason=reason,
                action_type="drop",
                action_bin=action,
                action_x=x,
                wait_ticks=0,
                hold_ticks=env_cfg["fixed_hold_ticks"],
                latency_ms=ms,
                valid=True,
                snapshot=latest,
                merges=len(local),
                clears=learning["removals"],
                e_before=v0,
                e_after=v1,
                applicable_corner=bool((kinds >= p.K - 3).any()),
                current=current,
            )
            for i, name in enumerate(NAMES):
                row["before_" + name] = float(values[i])
                row["after_" + name] = float(next_values[i])
            decisions.append(row)
        if debug and (drops <= 600 or learning["removals"] or drops == first_high):
            scene = from_public(ob, p, danger, tick=ticks - elapsed)
            overlays.append(
                dict(drop=drops, stage="before", action_x=x, **overlay(scene))
            )
        values, ob = next_values, nxt

    end_hash = env.state_hash()
    final = 0.0 if reason == "gameover" else float(values @ weights)
    error = abs(discounted - scale * (factor * final - initial))
    if error > 1e-7 or score != env.score:
        raise ValueError("potential telescope or raw score drift")
    count = len(cycles)
    cycles.append(
        cycle(
            count,
            start,
            (drops, ticks, score),
            "gameover" if reason == "gameover" else "censored",
            safe,
            before=hashes[-1] if hashes else before_hash,
            after=end_hash,
        )
    )
    if sum(c["score_delta"] for c in cycles) != score:
        raise ValueError("incomplete cycle ledger")
    for h in study["design"]["protocol"]["fixed_drop_horizons"]:
        if h not in raw_at and reason == "gameover":
            raw_at[h] = score
    game = dict(
        episode=episode,
        seed=game_seed,
        score=score,
        drops=drops,
        decisions=drops,
        ticks=ticks,
        waits=0,
        watermelon=first_high is not None,
        first_high_stage_drop=first_high,
        first_clear_drop=first_clear,
        second_clear_drop=cycles[1]["end_drop"] if count >= 2 else None,
        first_clear_tick=cycles[0]["end_tick"] if count else None,
        first_corner_drop=first_corner,
        first_corner_position=first_corner_position,
        first_large_position=first_large,
        number_removed=count,
        max_tier=max(high, max(tokens, default=-1)),
        merges=len(events),
        longest_chain=trace.longest,
        same_drop_extensions=trace.same_drop,
        cross_drop_extensions=trace.cross_drop,
        termination_reason=reason,
        simulator_reason=core_reason,
        illegal=illegal,
        runtime_s=time.perf_counter() - origin,
        latency_ms=latency,
        raw_at=raw_at,
        post_top_drops=phases["post_top"],
        base_reward=base,
        shaping_sum=shape,
        discounted_shaping=discounted,
        telescope_error=error,
        min_margin=min_margin,
        initial_hash=before_hash,
        final_hash=end_hash,
        search_calls=0,
        **{
            "drop_mean_" + k: float(features[i] / max(1, drops))
            for i, k in enumerate(NAMES)
        },
        **{
            "time_mean_" + k: float(timed[i] / max(1, ticks))
            for i, k in enumerate(NAMES)
        },
    )
    if noise:
        game["sensor"] = noise.counts.copy()
    return dict(
        game=game,
        cycles=cycles,
        decisions=decisions,
        replay=dict(
            seed=game_seed,
            tokens=tokens,
            actions=actions,
            ticks=durations,
            scores=scores,
            hashes=hashes,
            final_hash=end_hash,
            merges=events,
            frames=overlays,
        ),
    )
