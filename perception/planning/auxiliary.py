"""Censored labels supervise optional heads. PPO gradients stay on policy."""

import numpy as np
import torch
from torch.nn import functional as F


def binary_summary(p, y):
    n = len(p)
    total = int(y.sum())
    result = dict(
        n=n, positives=total, auroc=None, average_precision=None, brier=None, ece=None
    )
    if n == 0:
        return result
    result["brier"] = float(np.square(p - y).mean())
    bins = np.minimum((p * 10).astype(int), 9)
    result["ece"] = (
        sum(abs(float((p[bins == i] - y[bins == i]).sum())) for i in range(10)) / n
    )
    if 0 < total < n:
        # Equal probabilities are one threshold, independent of tie order.
        order = np.argsort(-p, kind="stable")
        k = np.r_[np.flatnonzero(np.diff(p[order])) + 1, n]
        tp = np.cumsum(y[order])[k - 1]
        fp = k - tp
        result["auroc"] = float(
            (np.diff(np.r_[0, fp]) * (tp + np.r_[0, tp[:-1]])).sum()
            / (2 * total * (n - total))
        )
        result["average_precision"] = float(
            np.sum((tp / k) * np.diff(np.r_[0, tp])) / total
        )
    return result


def norm(loss, params):
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return (
        torch.stack([g.square().sum() for g in grads if g is not None])
        .sum()
        .sqrt()
        .item()
    )


class Auxiliary:
    def __init__(self, settings):
        self.active = settings["auxiliary"]
        self.weight = settings["aux_weight"]
        self.names = ("cycle", "survival")
        self.use = (self.active in ("H1", "H3"), self.active in ("H2", "H3"))
        self.calibration = []
        self.loss = []
        self.first = {}

    def total(self, model, ppo, pred, batch, measure):
        labels = batch["aux_target"]
        mask = batch["aux_valid"]
        bce = F.binary_cross_entropy_with_logits(pred, labels, reduction="none")
        loss = (bce * mask).sum(0) / mask.float().sum(0).clamp_min(1.0)
        objective = (
            sum(x for x, on in zip(loss.unbind(), self.use, strict=True) if on)
            * self.weight
        )
        if not self.first:
            params = list(model.parameters())
            self.first = dict(
                ppo_grad=norm(ppo, params), aux_grad=norm(objective, params)
            )
        if measure:
            self.calibration.append(
                torch.cat([pred.sigmoid(), labels, mask.float()], 1)
                .detach()
                .cpu()
                .numpy()
            )
        self.loss.append(loss.detach().cpu().numpy())
        return ppo + objective

    def metrics(self):
        out = self.first
        recorded = np.concatenate(self.calibration)
        for i, name in enumerate(self.names):
            if not self.use[i]:
                continue
            keep = recorded[:, i + 4] > 0.5
            stats = binary_summary(recorded[keep, i], recorded[keep, i + 2])
            out.update({name + "_" + k: v for k, v in stats.items()})
            out[name + "_loss"] = float(np.mean(self.loss, axis=0)[i])
        return out
