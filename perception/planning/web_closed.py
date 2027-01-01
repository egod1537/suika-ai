"""Replayable RGB-only play on the existing Classic site.

The page controller can click, move time forward and look at pixels. The
scorer checks proposals, records outcomes and pairs them with a separate
public-state run. No scorer observations go back into the camera.
"""

import time
from functools import partial

import numpy as np
import torch

from experiment_runtime.worker import read
from perception.adapters.web import browser
from perception.data.provider_web import web_profile
from perception.data.schemas import digest, write_json
from perception.inference.web_panel import result_screen

from .closed import reports
from .evaluation import actor_scores
from .isolated import camera
from .policy import Actor, spec_from_dict
from .proposal import compatible
from .state import seed_for
from .web_resume import commit_game, restore

# Inspect drawn pixels only. Advance by small clock increments until the
# recentered guide is visible, or until a visible dialog covers the board.
FOLLOW = """async () => {
  const ctx = document.getElementById("board").getContext("2d");
  let ticks = 0;
  for (let i=0; i<78; ++i) {
    const dt = i ? 4 : 8;
    await classic.present(dt);
    ticks += dt;
    const v = ctx.getImageData(950,206,20,797).data;
    let clear = 0, center = 0;
    for (let r=9;r<29;++r) {
      for(let j=80*r+32;j<80*r+48;j+=4) {
        if (Math.min(v[j],v[j+1],v[j+2])>=249) ++center;
      }
    }
    if(center>=60) return ticks;
    const low = j=>Math.min(v[j],v[j+1],v[j+2]);
    for(let j=0;j<v.length;j+=80) {
      if (low(j)>=243 || low(j+76)>=243) continue;
      let full = true;
      for(let p=j+28;p<=j+48;p+=4) if(low(p)<250) {full=false;break;}
      if(full && (++clear>=20 || (j<35*80 && clear>=8))) return ticks;
    }
    if (ctx.getImageData(25,25,1,1).data[0]<145) return ticks;
  }
  return ticks;
}"""


def copy_pixels(destination, source):
    """Transfer the full viewport from a strided RGBA readback into shared RGB."""
    if (
        source.shape != destination.shape
        or source.shape[-1] != 3
        or source.dtype != np.uint8
        or destination.dtype != np.uint8
    ):
        raise ValueError("unexpected RGB transport")
    # NumPy's generic three-byte assignment can enter its slow innermost loop.
    for i in range(3):
        destination[:, :, i] = source[:, :, i]


def window(client, view, t, *, advance):
    values = []
    started = time.perf_counter()
    for i in range(4):
        if i and advance:
            view.present(2)
        before = time.perf_counter()
        target = client.pixels[i]
        copy_pixels(target, view.public_rgb())
        # The initial board is paused. Its four real captures can share one
        # physics tick, so use elapsed wall time for that short static window.
        timestamp = (t + 2 * i) / 50 if advance else t / 50 + (before - started)
        values.append((timestamp, target))
    return values, before, started


def predict(client, frames, before, started):
    data = client.predict(frames)
    total = 1000 * (time.perf_counter() - before)
    metrics = data["timing"]
    metrics["window_ms"] = 1000 * (time.perf_counter() - started)
    metrics["capture_span_ms"] = 1000 * (before - started)
    metrics["observation_span_ms"] = 1000 * (frames[-1][0] - frames[0][0])
    metrics["readback_ms"] = max(0, total - metrics["end_to_end_ms"])
    metrics["end_to_end_ms"] = total
    return data


def apply(view, x):
    view.page.evaluate(
        """async x=>{
        await classic.aim(x);
        await classic.drop();
        await classic.aim(3.104);
    }""",
        x,
    )


def score(row, view):
    env = view.env
    state = env.frame_state()
    row.update(
        score=int(env.score),
        game_ticks=state["total_ticks"],
        terminal=bool(env.is_finished()),
        reason=state["termination_reason"],
    )
    for o in state["objects"]:
        row["max_tier"] |= o["type"] == 10
        row["tier_peak"] = max(row["tier_peak"], o["type"] + 1)
    if row["length"]:
        _, _, term, trunc, info = env.last_result()
        row.update(terminal=term, truncated=trunc)
        if info["error"]:
            row.update(error=True, reason="physics_error")
    return state


def play(c, client, view, idx, n, suite, prior_errors=0):
    begin = time.perf_counter()
    seed = seed_for("game", suite, c.req.seed, c.options.get("offset", 0) + idx)
    view.reset(seed)
    row = dict(
        episode=idx,
        seed=seed,
        score=0,
        length=0,
        game_ticks=0,
        terminal=False,
        truncated=False,
        error=False,
        max_tier=False,
        tier_peak=0,
        reason=None,
        illegal=0,
        no_action=0,
        inputs=0,
        terminal_checks=0,
        terminal_correct=0,
        terminal_hits=0,
        confidence=[],
        ui=[],
        misses=[],
        latency=[],
        stages=[],
        rejections=[],
        actions=[],
        commands=[],
        verified_ui=0,
        verified_score=0,
        score_read=0,
        early_rejections=0,
        initial_clock="paused_screen_wall_seconds",
        playing_clock="presented_ticks_at_50_hz",
    )
    elapsed = 0
    t = 0
    for turn in range(2001):
        if c.stopping():
            raise InterruptedError
        if turn:
            elapsed = view.page.evaluate(FOLLOW)
            view.present(10)
            t += elapsed + 10
        issue = None
        for attempt in range(3):
            frames, before, started = window(client, view, t, advance=bool(turn))
            result = predict(client, frames, before, started)
            latest = frames[-1]
            t += 6
            timing = result["timing"]
            a = result["proposal"]
            # A guide can disappear during the hold. Wait for pixels of the
            # next preview or the result dialog before scoring this frame.
            if a["rejection_reason"] == "not_ready" and attempt < 2:
                # Keep all attempts in the timing and abstention denominators.
                row["early_rejections"] += 1
                row["inputs"] += 1
                row["no_action"] += 1
                row["rejections"].append("not_ready")
                row["stages"].append(timing)
                row["latency"].append(timing["end_to_end_ms"])
                t += view.page.evaluate(FOLLOW)
                continue
            # Scoring starts after the evaluation of the four public frames.
            state = score(row, view)
            done = row["terminal"] or row["truncated"]
            row["terminal_checks"] += 1
            row["terminal_correct"] += int(
                result["phase"] == ("game_over" if done else "playing")
            )
            ready = a["action_type"] == "drop" and a["policy_ready"]
            if done != result_screen(latest[1]):
                row.update(
                    error=True,
                    reason="result_screen_mismatch",
                    illegal=int(done and ready),
                )
                break
            if result_screen(latest[1]):
                row["terminal_hits"] = int(result["phase"] == "game_over" and not ready)
                if ready:
                    row.update(error=True, illegal=1, reason="terminal_proposal")
                break
            if turn == 2000:
                row.update(truncated=True, reason="decision_cap")
                break
            row["inputs"] += 1
            row["stages"].append(timing)
            row["latency"].append(timing["end_to_end_ms"])
            if result["objects"] is not None:
                row["misses"].append(abs(len(state["objects"]) - result["objects"]))
            if ready and time.perf_counter() - before <= a["valid_until"] - latest[0]:
                break
            row["no_action"] += 1
            reason = a.get("rejection_reason") or "transport_expiry"
            row["rejections"].append(reason)
            issue = dict(
                reason=reason,
                ui=result["predicted_ui"],
                flags=result["flags"],
                objects=result["objects"],
                timing=timing,
            )
            if attempt < 2:
                view.present(4)
                t += 4
        else:
            row.update(error=True, reason="reobservation_exhausted", last_failure=issue)
        if row["error"] or row["terminal"] or row["truncated"]:
            if row["error"]:
                view.page.screenshot(path=str(c.path / f"reject-{idx}.png"))
                write_json(
                    c.path / f"reject-{idx}.json",
                    dict(result=result, clocks=t, state=state["can_drop"]),
                )
            break
        action = a["action_bin"]
        x = a["world_x"]
        if (
            type(action) is not int
            or not 0 <= action < 512
            or not state["can_drop"]
            or abs(view.env.action_position(action) - x) > 2e-6
            or latest[0] != a["observation_timestamp"]
        ):
            row.update(error=True, illegal=1, reason="invalid_proposal")
            break
        apply(view, x)
        if view.session.action != action or view.env.frame_state()["turn"] != turn + 1:
            row.update(error=True, illegal=1, reason="unconfirmed_drop")
            break
        predicted = result["predicted_ui"]
        row["score_read"] += int(predicted.get("score") is not None)
        row["verified_score"] += int(predicted.get("score") == state["score"])
        row["verified_ui"] += int(
            predicted["current_type"] == state["current_token"]
            and predicted["next_type"] == state["next_token"]
        )
        row["confidence"].append(a["confidence"])
        row["ui"].append(a["observation_confidence"])
        row["actions"].append(action)
        row["length"] += 1
        row["commands"].append(
            dict(
                tick=state["total_ticks"],
                action=action,
                position=x,
                after=view.env.state_hash(),
            )
        )
        c.progress(
            "web_rgb",
            idx,
            n,
            "episodes",
            score=row["score"],
            decisions=row["length"],
            end_to_end_ms=timing["end_to_end_ms"],
            actor_ms=timing.get("actor_ms"),
            no_action=row["no_action"],
            errors=prior_errors,
        )
    row["final_hash"] = view.env.state_hash()
    row["wall_seconds"] = time.perf_counter() - begin
    return row


def evaluate(c):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    n = c.req.limits.max_episodes
    bundle = c.input("checkpoint")
    device = c.options["device"]
    suite = c.options["suite"]
    s = torch.load(bundle, map_location="cpu", weights_only=True)
    spec = spec_from_dict(s["spec"])
    if getattr(spec, "wait_ticks", ()):
        raise ValueError("fixed-drop web benchmark only")
    compatible(web_profile(), spec)
    actor = Actor(spec)
    actor.load_state_dict(s["model"])
    path = c.path / "gt.json"
    if c.resume:
        gt, rows, hashes = restore(c)
        reference_hash = c.resume["data"]["reference"]
    else:
        if path.exists() or path.is_symlink():
            raise ValueError("existing reference without a checkpoint")
        gt, _ = actor_scores(
            actor,
            n,
            suite=suite,
            base=c.req.seed,
            offset=c.options.get("offset", 0),
            pulse=partial(c.progress, "gt_only", unit="episodes"),
        )
        write_json(path, gt)
        rows, hashes = [], []
        reference_hash = digest(path)
        c.checkpoint("web_rgb", dict(next=0, reference=reference_hash, episodes=[]))
    del actor, s
    warm = []
    with browser() as view, camera(c, bundle, device) as client:
        view.reset(seed_for("warmup", c.req.seed))
        for i in range(5):
            result = predict(client, *window(client, view, i * 10, advance=False))
            warm.append(result["timing"]["end_to_end_ms"])
        for i in range(len(rows), n):
            row = play(c, client, view, i, n, suite, sum(r["error"] for r in rows))
            hashes = commit_game(c, row, gt[i], hashes, reference_hash)
            rows.append(row)
            valid = [r["score"] for r in rows if r["terminal"] and not r["error"]]
            c.progress(
                "web_rgb",
                i + 1,
                n,
                "episodes",
                force=True,
                score_mean=float(np.mean(valid)) if valid else None,
                errors=sum(r["error"] for r in rows),
                terminal=sum(r["terminal"] and not r["error"] for r in rows),
            )
            if c.stopping():
                raise InterruptedError
    isolation = read(c.path / "isolation.json")
    if n == 20:
        write_json(
            c.path / "batch.json",
            dict(rgb=rows, gt=gt, warmup=warm, isolation=isolation),
        )
        c.output("web-batch", "batch.json")
    return publish(c, rows, gt, bundle, device, suite, warm, isolation)


def placement_metrics(rows):
    """Count only completed games. No action sequence is needed for the chart."""
    counts = [0] * 16
    unique = set()
    best_tier = 0
    for row in rows:
        if row["error"] or not row["terminal"]:
            continue
        if len(row["actions"]) != row["length"]:
            raise ValueError("incomplete command history")
        best_tier = max(best_tier, row["tier_peak"])
        for a in row["actions"]:
            if type(a) is not int or not 0 <= a < 512:
                raise ValueError("out-of-range placement")
            counts[a // 32] += 1
            unique.add(a)
    return dict(
        distinct_targets=len(unique),
        tier_peak=best_tier,
        **{f"placement_{i:02}": n for i, n in enumerate(counts)},
    )


def publish(c, rows, gt, bundle, device, suite, warm, isolation):
    stats, info = reports(rows, gt, sum(r["wall_seconds"] for r in rows), device, suite)
    stats.update(
        web_view=True,
        action_bins=512,
        **placement_metrics(rows),
        score_max=max(
            (r["score"] for r in rows if r["terminal"] and not r["error"]), default=None
        ),
        decision_ui_accuracy=sum(r["verified_ui"] for r in rows)
        / max(1, sum(r["length"] for r in rows)),
    )
    if all("verified_score" in r for r in rows):
        drops = sum(r["length"] for r in rows)
        stats.update(
            score_read_rate=sum(r["score_read"] for r in rows) / drops
            if drops
            else None,
            score_accuracy=sum(r["verified_score"] for r in rows) / drops
            if drops
            else None,
            early_rejections=sum(r["early_rejections"] for r in rows),
        )
    info.update(warmup_ms=warm, summary=stats, isolation=isolation)
    write_json(c.path / "evaluation.json", info)
    c.output("evaluation", "evaluation.json", True)
    traces = []
    for r, g in zip(rows, gt, strict=True):
        traces.append(
            {
                k: r[k]
                for k in (
                    "seed",
                    "score",
                    "length",
                    "game_ticks",
                    "final_hash",
                    "error",
                    "terminal",
                    "commands",
                )
            }
        )
        for k in (
            "stages",
            "ui",
            "latency",
            "confidence",
            "misses",
            "actions",
            "commands",
            "last_failure",
            "final_hash",
        ):
            r.pop(k, None)
        r["gt_score"] = g["score"]
    write_json(c.path / "scores.json", rows)
    c.output("scores", "scores.json", True)
    write_json(
        c.path / "traces.json",
        dict(
            format="web-actions-v1", bundle=digest(bundle), suite=suite, episodes=traces
        ),
    )
    c.output("web-traces", "traces.json")
    return stats
