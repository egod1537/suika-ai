"""Detector-only adaptation using equal numbers of ordinary and late-game inputs."""

import math
import random
import time
from collections import Counter

import torch

from ..data.collate import batch_to, collate
from ..data.transforms import inputs
from ..models.decoder import decode
from ..models.loss import losses
from .metrics import Metrics, ratio
from .progress import sync


def block_order(ends, count, seed, chunk):
    """Bounded shard locality. Each full pass samples each window once."""
    if (
        not ends
        or not 0 < count
        or chunk <= 0
        or any(a >= b for a, b in zip([0] + ends, ends))
    ):
        raise ValueError("empty or unordered training shards")
    rng = random.Random(seed)
    order = []
    while len(order) < count:
        blocks = []
        for start, stop in zip([0] + ends, ends):
            episode = list(range(start, stop))
            rng.shuffle(episode)
            blocks.extend(episode[i : i + chunk] for i in range(0, len(episode), chunk))
        rng.shuffle(blocks)
        for group in blocks:
            order.extend(group)
    return order[:count]


def optimizer_for(model, settings):
    # Separate lower feature LR from the newly supervised rare class maps.
    model.ui.requires_grad_(False)
    model.temporal.requires_grad_(False)
    model.backbone.requires_grad_(settings["backbone_factor"] > 0)
    groups = [dict(params=model.dense.parameters(), lr=settings["lr"])]
    if settings["backbone_factor"]:
        groups.append(
            dict(
                params=model.backbone.parameters(),
                lr=settings["lr"] * settings["backbone_factor"],
            )
        )
    return torch.optim.AdamW(groups, weight_decay=settings["weight_decay"])


def train_epoch(model, optimizer, train, device, settings, base, seed, progress):
    model.train()
    model.ui.eval()
    total = settings["steps"]
    per = settings["batch"] // 2
    if len(train) != 2 or not per or per * 2 != settings["batch"]:
        raise ValueError("invalid mixed batch")
    order = [
        block_order(ds.ends, total * per, seed + i, settings["block"])
        for i, ds in enumerate(train)
    ]
    stats = []
    inventory = Counter()
    start = time.monotonic()
    weight = torch.ones(train[0].profile.types)
    weight[-2:] = settings["high_weight"]
    weight = weight.to(device)
    for step in range(total):
        progress(step, total)
        items = []
        for i, ds in enumerate(train):
            ds.augmentation_seed = seed + step * 7919 + i * 104729
            for j in order[i][step * per : (step + 1) * per]:
                item = ds[j]
                peaks = item[1]["heatmap"][-2:].eq(1)
                inventory.update(tier9=int(peaks[0].sum()), tier10=int(peaks[1].sum()))
                items.append(item)
        x, y = batch_to(collate(items), device)
        optimizer.zero_grad(set_to_none=True)
        loss, parts = losses(model(**x), y, base["loss"], class_weights=weight)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), settings["grad_clip"], error_if_nonfinite=True
        )
        optimizer.step()
        stats.append(
            torch.stack(
                [loss.detach(), norm.detach(), *(v.detach() for v in parts.values())]
            )
        )
    values = torch.stack(stats).mean(0).cpu().tolist()
    if not all(math.isfinite(v) for v in values):
        raise FloatingPointError("nonfinite mixed detector training")
    sync(device)
    return dict(
        zip(("loss", "grad_norm", *(k + "_loss" for k in parts)), values, strict=True)
    ) | dict(inventory, samples_s=total * per * 2 / (time.monotonic() - start))


def object_scores(metric):
    r = metric.report()
    c = metric.counts
    classes = {}
    for k in metric.p.type_ids:
        n, hit, pred = (c[f"{key}_{k}"] for key in ("gt", "tp", "pred"))
        classes[str(k)] = dict(
            n=n,
            hits=hit,
            pred=pred,
            f1=r["class_f1"][k],
            precision=ratio(hit, pred),
            recall=ratio(hit, n),
        )
    return dict(
        windows=r["frames"],
        objects=r["objects"],
        matches=r["matched"],
        predictions=r["predictions"],
        f1=r["f1"],
        precision=r["precision"],
        recall=r["recall"],
        small=r["group_recall"]["small"],
        center_px=r["errors"].get("center_distance_px", {}).get("mae"),
        radius=r["errors"].get("radius_m", {}).get("mae"),
        overflow=c["overflow"],
        classes=classes,
        raw_ece=r["ece"],
        calibration=r["calibration_bins"],
    )


@torch.inference_mode()
def assess(model, val, device, threshold, batch, progress):
    """Keep the parent's cutoff. Compare the same windows on both sides of training."""
    model.eval()
    results = {}
    calibration = Metrics(val[0].profile, 0.025)
    for tag, ds in zip(("ordinary", "late"), val, strict=True):
        metric = Metrics(ds.profile, 0.025)
        groups = {}
        for i in range(0, len(ds), batch):
            progress(i, len(ds))
            labels = []
            crops = []
            for j in range(i, min(len(ds), i + batch)):
                frames, meta = zip(*ds.raw(j), strict=True)
                if len(meta) != 4 or meta[-1]["episode_id"] != meta[0]["episode_id"]:
                    raise ValueError("incomplete temporal window")
                crops.append(
                    inputs(frames, [m["timestamp"] for m in meta], ds.geometry)
                )
                labels.append(meta[-1])
            out = {
                k: v.detach().cpu()
                for k, v in model(**batch_to(collate(crops), device)).items()
                if k != "ui"
            }
            if any(not torch.isfinite(v).all() for v in out.values()):
                raise FloatingPointError("nonfinite detector output")
            for j, meta in enumerate(labels):
                pred, flags = decode(
                    {k: v[j : j + 1] for k, v in out.items()},
                    ds.geometry,
                    threshold,
                    ds.profile.max_objects,
                )
                obs = {"objects": pred, "global": {}, "validity": flags}
                key = meta["episode_id"]
                if key not in groups:
                    groups[key] = Metrics(ds.profile, 0.025)
                for scores in (metric, groups[key], calibration):
                    scores.add(meta, obs, ds.geometry)
        results[tag] = object_scores(metric)
        results[tag]["episodes"] = {
            k: {t: v for t, v in object_scores(x).items() if t != "calibration"}
            for k, x in groups.items()
        }
    results["calibration"] = calibration.report()["calibration_bins"]
    return results


def rank(scores, reference, gate, settings):
    """Preserve ordinary detection before comparing support on both high tiers."""
    current = scores["ordinary"]
    high = scores["late"]
    for row in (current, high):
        if (
            row["overflow"]
            or not row["f1"]
            or row["f1"] < gate["minimum_f1"]
            or row["center_px"] is None
            or row["center_px"] > gate["center_px"]
            or (row["small"] or 0) < gate["small_recall"]
        ):
            return None
    if (
        current["f1"] < reference["ordinary"]["f1"] - settings["max_f1_loss"]
        or current["small"]
        < reference["ordinary"]["small"] - settings["max_small_loss"]
        or len(high["episodes"]) < settings["min_games"]
    ):
        return None
    focus = [high["classes"][k] for k in ("9", "10")]
    if any(
        sum(x["classes"][k]["n"] > 0 for x in high["episodes"].values())
        < settings["min_games"]
        or row["n"] < settings["min_support"]
        or (row["recall"] or 0) < settings["min_recall"]
        or (row["precision"] or 0) < settings["min_precision"]
        for k, row in zip(("9", "10"), focus, strict=True)
    ):
        return None
    return (
        min(row["f1"] for row in focus),
        high["f1"],
        current["f1"],
        -current["center_px"],
    )
