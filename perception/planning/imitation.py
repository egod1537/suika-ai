"""R3 supervised visit matching. No teacher state is placed in the PPO buffer."""

import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from .learning import imitation
from .policy import distribution, pack, tensor_inputs
from .rollout import spec_for
from .state import FEATURES, Profile, environment, seed_for
from .teacher_data import SearchDataset
from .train_utils import Training, initialize


class Blocks:
    """Shuffle complete episodes and then roots in bounded windows. Each appears once."""

    def __init__(self, ds, *, cache_mib=64):
        self.ds = ds
        self.cache = {}
        self.remaining = cache_mib * 1024**2
        self.count = ds.length

    def read(self, i):
        if i in self.cache:
            return self.cache[i]
        data = self.ds.load(i)
        size = sum(x.nbytes for x in data.values())
        if size <= self.remaining:
            self.remaining -= size
            self.cache[i] = data
        return data

    def batches(self, batch, seed=None):
        rng = np.random.default_rng(seed) if seed is not None else None
        order = np.arange(len(self.ds.items))
        if rng:
            rng.shuffle(order)
        carry = {}
        rows = 0
        for pos, i in enumerate(order):
            record = self.read(int(i))
            for k, x in record.items():
                carry.setdefault(k, []).append(x)
            rows += len(record["step"])
            last = pos == len(order) - 1
            if rows < 1024 and not last:
                continue
            block = {k: np.concatenate(v) for k, v in carry.items()}
            indices = np.arange(rows)
            if rng:
                rng.shuffle(indices)
            end = rows if last else rows - rows % batch
            for j in range(0, end, batch):
                ids = indices[j : j + batch]
                yield {k: x[ids] for k, x in block.items()}
            carry = {k: [x[indices[end:]]] for k, x in block.items()}
            rows -= end
            del block


def normalization(blocks, pulse):
    # Only completed training games contribute. Sum in fp64.
    n = 0
    total = squares = 0.0
    for i in range(len(blocks.ds.items)):
        pulse(i)
        d = blocks.read(i)
        x = d["remaining_return"][d["return_valid"]].astype(np.float64)
        n += len(x)
        total += x.sum()
        squares += x @ x
    if not n:
        raise ValueError("no known training returns")
    mean = float(total / n)
    scale = math.sqrt(max(0.0, squares / n - mean**2))
    return dict(
        value_mean=mean, reward_scale=scale if scale > 1.0e-6 else 1.0, known_returns=n
    )


def ranking(logits, best, q, visits, variance):
    """Compare the best sampled action to observed alternatives only."""
    known = visits > 0
    n = visits.float().clamp_min(1.0)
    se2 = (variance + 1.0) / n
    gaps = q.gather(1, best) - q
    uncertainty = se2.gather(1, best) + se2
    weight = torch.where(
        known & (gaps > 0.0), gaps.square() / (gaps.square() + uncertainty), 0.0
    )
    pairwise = F.softplus(logits - logits.gather(1, best))
    return (weight * pairwise).sum() / weight.sum().clamp_min(1.0)


def targets(data, cfg):
    def tensor(x):
        return torch.as_tensor(x, device=cfg["device"])

    inputs = pack({k: data[k] for k in FEATURES}, observable=True)
    if not np.array_equal(inputs["action_mask"], data["action_mask"]):
        raise ValueError("teacher requires a hidden action mask")
    x = tensor_inputs(inputs, cfg["device"], trim=cfg["device"] == "cpu")
    scores = (data["remaining_return"] - cfg["value_mean"]) / cfg["reward_scale"]
    return (
        x,
        tensor(data["pi"]),
        tensor(scores.astype(np.float32)),
        tensor(data["return_valid"]),
    )


def train_epoch(t, blocks, pulse):
    cfg = t.cfg
    t.model.train()
    total = np.zeros(5)
    done = 0
    seed = seed_for("imitation-train", t.c.req.seed, t.epoch)
    for d in blocks.batches(cfg["batch"], seed):
        pulse(done)
        x, pi, ret, known = targets(d, cfg)
        t.opt.zero_grad(set_to_none=True)
        logits, v = t.model(x)
        loss, ce, huber = imitation(
            logits, v, x["action_mask"], pi, ret, known, value_coef=cfg["value_coef"]
        )
        aux = logits.new_zeros(())
        if cfg["rank_coef"]:
            best = np.where(d["observed"], d["q"], -np.inf).argmax(1)[:, None]
            aux = ranking(
                logits,
                torch.as_tensor(best, device=t.device),
                *(
                    torch.as_tensor(d[k], device=t.device)
                    for k in ("q", "visits", "variance")
                ),
            )
            loss = loss + cfg["rank_coef"] * aux
        if not torch.isfinite(loss).item():
            raise FloatingPointError("nonfinite imitation loss")
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(
            t.model.parameters(), cfg["grad_clip"], error_if_nonfinite=True
        )
        t.opt.step()
        t.schedule.step()
        t.step += 1
        total += torch.stack((loss, ce, huber, aux, grad)).detach().cpu().numpy() * len(
            pi
        )
        done += len(pi)
    if done != blocks.count:
        raise ValueError("training sample count changed")
    return dict(
        zip(
            ("loss", "ce", "critic_loss", "ranking_loss", "grad_norm"),
            map(float, total / done),
            strict=True,
        )
    )


@torch.inference_mode()
def evaluate(t, blocks, pulse):
    t.model.eval()
    cfg = t.cfg
    ce = kl = absolute = squares = regret = 0.0
    matched = matched3 = n = count = observed = 0
    for d in blocks.batches(cfg["batch"]):
        pulse(n)
        x, pi, _, _ = targets(d, cfg)
        z, v = t.model(x)
        _, logp, _ = distribution(z, x["action_mask"])
        lp = logp.masked_fill(~x["action_mask"], 0.0)
        ce -= float((pi * lp).sum().item())
        kl += float((pi * (pi.clamp_min(1.0e-12).log() - lp)).sum().item())
        order = np.argsort(-logp.cpu().numpy(), kind="stable")[:, :3]
        first = order[:, 0]
        ids = np.arange(len(first))
        target = d["pi"].argmax(1)
        matched += int(np.sum(first == target))
        matched3 += int((order == target[:, None]).any(1).sum())
        seen = d["observed"][ids, first]
        best = np.where(d["observed"], d["q"], -np.inf).max(1)
        regret += float((best - d["q"][ids, first])[seen].sum())
        observed += int(seen.sum())
        pred = v.cpu().numpy() * cfg["reward_scale"] + cfg["value_mean"]
        err = (pred - d["remaining_return"])[d["return_valid"]].astype(np.float64)
        absolute += float(np.abs(err).sum())
        squares += float(err @ err)
        count += len(err)
        n += len(pi)
    if n != blocks.count:
        raise ValueError("validation sample count changed")
    return dict(
        val_ce=ce / n,
        kl=kl / n,
        top1=matched / n,
        top3=matched3 / n,
        sampled_coverage=observed / n,
        sampled_regret=regret / observed if observed else None,
        value_mae=absolute / count if count else None,
        value_rmse=math.sqrt(squares / count) if count else None,
    )


def train(c):
    opts = c.options
    device = opts["device"]
    initialize(c.req.seed, device)
    classic = "study" in opts
    if classic:
        from merge_sim import Simulator

        from experiment_runtime.studies import CLASSIC

        p = Profile.of(Simulator(CLASSIC), CLASSIC, classic=True)
    else:
        p = Profile.of(environment())
    path = c.input("dataset")
    train = Blocks(SearchDataset(path, p, "train", classic_study=classic))
    validation = Blocks(
        SearchDataset(path, p, "validation", classic_study=classic), cache_mib=16
    )
    if classic:
        teacher = train.ds.manifest["search"]["study"]["experiment"]
        if teacher["id"] != opts["study"]["experiment"]["source"]:
            raise ValueError("wrong teacher collection")
    epochs = c.req.limits.max_epochs

    def pulse(i):
        if c.stopping():
            raise InterruptedError
        c.progress("normalization", i, len(train.ds.items), "episodes")

    cfg = dict(
        device=device,
        head=opts["head"],
        batch=opts["batch"],
        lr=opts["lr"],
        value_coef=opts.get("value_coef", 1.0),
        **(
            dict(teacher_samples=train.count, teacher_config=teacher["id"])
            if classic
            else {}
        ),
        rank_coef=opts["rank_coef"],
        grad_clip=1.0,
        epochs=epochs,
        patience=opts["patience"],
        **(
            normalization(train, pulse)
            if opts.get("value_coef", 1.0)
            else dict(value_mean=0.0, reward_scale=1.0, known_returns=0)
        ),
    )
    t = Training(c, cfg, spec_for(opts["head"]), "imitation", data_hash=train.ds.hash)
    t.optimizer(epochs * math.ceil(train.count / cfg["batch"]))
    if not t.resume():
        t.save(dict(stale=0))
    stale = t.extra.get("stale", 0)
    best = t.extra.get("best_metrics")
    initial = next(t.model.parameters()).detach().cpu().clone()
    if not math.isfinite(float(cfg["reward_scale"])):
        raise ValueError("return scale")
    target = epochs * train.count

    while t.epoch < epochs and stale < cfg["patience"]:
        start = time.perf_counter()

        def report(i):
            if c.stopping():
                raise InterruptedError
            t.beat("imitation", t.epoch * train.count + i, target, "examples")

        def val(i):
            if c.stopping():
                raise InterruptedError
            t.beat("imitation_val", i, validation.count, "examples")

        metrics = train_epoch(t, train, report)
        duration = time.perf_counter() - start
        metrics.update(evaluate(t, validation, val))
        t.epoch += 1
        metrics.update(
            epoch=t.epoch,
            step=t.step,
            examples=t.epoch * train.count,
            samples_s=train.count / duration,
            wall_seconds=t.elapsed(),
            device=device,
            algorithm=t.algorithm,
        )
        # Model selection here is for the auxiliary pretraining objective only.
        # Promotion is decided separately by held-out gameplay and latency.
        improved = -metrics["val_ce"] > t.best
        if improved:
            best = metrics.copy()
            t.best = -metrics["val_ce"]
            stale = 0
        else:
            stale += 1
        t.log(metrics)
        t.save(dict(stale=stale, best_metrics=best), best=improved)
        t.beat(
            "imitation",
            t.epoch * train.count,
            target,
            "examples",
            force=True,
            loss=metrics["loss"],
            val_ce=metrics["val_ce"],
            kl=metrics["kl"],
            samples_s=metrics["samples_s"],
            eta=(epochs - t.epoch) * (time.perf_counter() - start),
        )
    change = float((next(t.model.parameters()).detach().cpu() - initial).abs().max())
    if not best or (not c.resume and not change > 0):
        raise FloatingPointError("no imitation update")
    sha = t.export()
    if classic:
        c.output("metrics", "epochs.jsonl")
        c.output("latest", "latest.pt")
        c.output("best", "best.pt")
    return dict(
        algorithm=t.algorithm,
        device=device,
        params=t.params,
        actor_sha256=sha,
        seconds=t.elapsed(),
        epochs=t.epoch,
        step=t.step,
        max_weight_delta=change,
        teacher_samples=train.count,
        train_decisions=train.count,
        val_decisions=validation.count,
        examples=t.epoch * train.count,
        early_stop=t.epoch < epochs,
        best_epoch=best["epoch"],
        **{
            k: best[k]
            for k in (
                "top1",
                "top3",
                "kl",
                "val_ce",
                "value_mae",
                "value_rmse",
                "sampled_coverage",
                "sampled_regret",
                "samples_s",
            )
        },
    )
