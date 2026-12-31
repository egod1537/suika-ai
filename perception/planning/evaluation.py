"""Evaluation harness. The actor only sees the packed public observation."""

import time

import numpy as np
import torch

from perception.data.schemas import write_json

from .metrics import summary
from .policy import Actor, distribution, load_actor, pack, tensor_inputs
from .rollout import environment_for, spec_for
from .state import InvalidPhysics, seed_for, step


@torch.inference_mode()
def actor_scores(
    actor,
    count,
    *,
    suite="validation",
    base=28131,
    offset=0,
    observable=True,
    device="cpu",
    stochastic=False,
    pulse=lambda *_: None,
    existing=(),
    save=lambda *_: None,
    noise=None,
):
    start = time.perf_counter()
    from .public_state import visible
    from .rollout import compatible_head

    env, profile = environment_for(compatible_head(actor.spec))
    if getattr(actor.spec, "wait_ticks", ()):
        raise ValueError("fixed-drop evaluator only")
    actor.eval()
    records = {r["episode"]: r for r in existing}
    for idx in range(count):
        if idx in records:
            continue
        seed = seed_for("game", suite, base, offset + idx)
        rng = np.random.default_rng(seed_for("eval-sample", suite, base, offset + idx))
        ob, _ = env.reset(seed)
        if noise is not None:
            noise.reset(seed_for("eval-sensor", suite, base, offset + idx))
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
            reason=None,
            latency=[],
            illegal=0,
        )
        for t in range(profile.max_turns):
            before = time.perf_counter()
            b = pack(
                {k: np.expand_dims(v, axis=0) for k, v in ob.items()},
                observable=observable,
            )
            if noise is not None:
                b = noise(b)
            if hasattr(actor.spec, "wait_ticks"):
                b = visible(b, actor.spec)
            x = tensor_inputs(b, device)
            logits = actor(x)
            p = distribution(logits, x["action_mask"])[0][0].cpu().numpy()
            action = (
                int(rng.choice(len(p), p=p.astype(float) / p.astype(float).sum()))
                if stochastic
                else int(p.argmax())
            )
            row["latency"].append((time.perf_counter() - before) * 1000)
            if not ob["action_mask"][action]:
                row.update(illegal=1, error=True, reason="illegal_proposal")
                break
            try:
                if actor.spec.x_bounds:
                    ob, r, term, trunc, info = env.step_classic(
                        action, actor.spec.hold_ticks
                    )
                    if info["error"]:
                        raise InvalidPhysics(str(info["termination_reason"]))
                else:
                    ob, r, term, trunc, info = step(env, action)
            except InvalidPhysics as e:
                row.update(error=True, reason=str(e))
                break
            if info["score"] - row["score"] != r:
                raise ValueError("reward mismatch")
            row.update(
                score=info["score"],
                game_ticks=info["total_physics_ticks"],
                length=t + 1,
                terminal=term,
                truncated=trunc,
                reason=info["termination_reason"],
            )
            row["max_tier"] |= any(
                m["result_type"] == profile.K - 1 for m in info["merge_events"]
            )
            if t % 32 == 0:
                pulse(idx, count)
            if term or trunc:
                break
        records[idx] = row
        save(row)
        pulse(idx + 1, count)
    rows = [records[i] for i in range(count)]
    result = summary(rows, max(time.perf_counter() - start, 0.0001))
    return rows, result | dict(
        illegal=sum(r["illegal"] for r in rows),
        action_mode="sample" if stochastic else "argmax",
        mask="observable" if observable else "oracle",
        suite=suite,
        observation="GT public" if noise is None else "perturbed public",
        mcts_calls=0,
    )


def actor_copy(model):
    actor = Actor(model.spec)
    actor.load_state_dict(
        {
            k: v
            for k, v in model.state_dict().items()
            if not k.startswith(("critic.", "auxiliary."))
        }
    )
    return actor.eval()


class UniformPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.spec = spec_for("surface")

    def forward(self, b):
        return torch.zeros_like(b["action_mask"], dtype=torch.float32)


def evaluate(c):
    from experiment_runtime.worker import read

    from .train_utils import initialize

    initialize(c.req.seed, "cpu")
    uniform = c.options.get("uniform", False)
    if uniform:
        actor = UniformPolicy()
        meta = {"hash": None}
    else:
        path = c.input("checkpoint")
        meta = read(c.path / "inputs.json")["checkpoint"]
        actor = load_actor(path, meta["hash"])
    if bool(actor.spec.x_bounds) != (c.req.profile_id == "classic512"):
        raise ValueError("actor does not match evaluation suite")
    n = c.req.limits.max_episodes
    d = c.path / "scores"
    d.mkdir(exist_ok=True)
    existing = [r for i in range(n) if (r := read(d / f"{i}.json"))]

    def save(row):
        write_json(d / f"{row['episode']}.json", row)
        c.checkpoint("eval", dict(next=row["episode"] + 1))

    def pulse(i, n):
        c.progress("actor_only", i, n, "episodes")
        if c.stopping():
            c.checkpoint("eval", dict(next=i))
            raise InterruptedError

    noise = None
    if c.options.get("measured"):
        from .noise import MeasuredNoise

        noise = MeasuredNoise(c.input("dataset"), actor.spec)
    rows, result = actor_scores(
        actor,
        n,
        suite=c.options["suite"],
        base=c.req.seed,
        noise=noise,
        observable=c.options.get("observable", True),
        pulse=pulse,
        existing=existing,
        save=save,
        stochastic=uniform or c.options.get("stochastic", False),
    )
    for row in rows:
        row.pop("latency")
    write_json(c.path / "scores.json", rows)
    c.output("scores", "scores.json", True)
    return result | dict(
        noise_profile=c.req.dataset_id,
        agent="random" if uniform else "actor",
        unsupported_noise_types=noise.unseen if noise else [],
        actor_sha256=meta["hash"],
        action_bins=actor.spec.actions,
        parameters=sum(a.numel() for a in actor.parameters()),
    )
