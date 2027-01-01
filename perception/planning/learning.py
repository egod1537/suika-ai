"""On-policy PPO losses and the separate weighted imitation objective."""

import torch
from torch.nn import functional as F

from .policy import distribution


def gae(
    reward,
    value,
    next_value,
    terminated,
    truncated,
    valid,
    *,
    gamma=0.995,
    lam=0.95,
    duration=None,
):
    if not (0 < gamma <= 1 and 0 <= lam <= 1):
        raise ValueError("discount")
    if any(
        x.shape != reward.shape
        for x in (value, next_value, terminated, truncated, valid)
    ):
        raise ValueError("GAE shape")
    if duration is not None:
        if (
            duration.shape != reward.shape
            or not torch.isfinite(duration).all()
            or (duration <= 0).any()
        ):
            raise ValueError("invalid duration in reference intervals")
        gammas = torch.pow(gamma, duration)
        lambdas = torch.pow(lam, duration)
    adv = torch.zeros_like(value)
    future = torch.zeros_like(reward[0])
    for i in range(len(reward) - 1, -1, -1):
        # The real final observation is used for a time limit. Recursion always
        # ends at resets and invalid transitions, including dropped physics errors.
        bootstrap = valid[i] & ~terminated[i]
        cont = bootstrap & ~truncated[i]
        g, l = (gamma, lam) if duration is None else (gammas[i], lambdas[i])
        delta = reward[i] + g * torch.where(bootstrap, next_value[i], 0.0) - value[i]
        future = torch.where(
            valid[i], delta + g * l * torch.where(cont, future, 0.0), 0.0
        )
        adv[i] = future
    return adv, adv + value


def normalize(adv):
    return (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-8)


def loss(
    logits, value, inputs, *, version, clip=0.2, value_coef=0.5, entropy_coef=0.01
):
    if inputs["version"] != version:
        raise ValueError("stale policy_version")
    legal = inputs["action_mask"]
    a = inputs["actions"][:, None]
    if not legal.gather(1, a).all().item():
        raise ValueError("illegal action")
    _, lp, entropy = distribution(logits, legal)
    logratio = lp.gather(1, a).squeeze(1) - inputs["old_logp"].detach()
    ratio = logratio.exp()
    adv = inputs["advantage"].detach()
    actor = -torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).mean()
    critic = F.smooth_l1_loss(value, inputs["target"].detach())
    ent = entropy.mean()
    total = actor + value_coef * critic - entropy_coef * ent
    with torch.no_grad():
        metrics = torch.stack(
            [
                total,
                actor,
                critic,
                ent,
                ((ratio - 1) - logratio).mean(),
                ((ratio - 1).abs() > clip).float().mean(),
            ]
        )
    return total, metrics


def imitation(logits, value, legal, pi, target, known, *, value_coef=1.0):
    _, lp, _ = distribution(logits, legal)
    if (
        (pi[~legal] != 0).any().item()
        or (pi < 0).any().item()
        or not torch.allclose(pi.sum(-1), torch.ones_like(target), atol=1e-5)
    ):
        raise ValueError("invalid expert distribution")
    ce = -(pi * lp.masked_fill(~legal, 0.0)).sum(-1).mean()
    critic = (
        F.smooth_l1_loss(value, target, reduction="none") * known
    ).sum() / known.float().sum().clamp_min(1)
    return ce + value_coef * critic, ce, critic
