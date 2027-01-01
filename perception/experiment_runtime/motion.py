"""Fixed detector, causal temporal ablations and supervised ROI motion probes."""

import gzip
import json
import time
from collections import Counter, defaultdict

import numpy as np
import torch

from perception.data.dataset import WindowDataset
from perception.data.motion import replay_frames
from perception.data.schemas import digest, write_json
from perception.inference.motion import History, MotionHead, infer, masked_loss
from perception.inference.predictor import Predictor
from perception.inference.web_panel import is_web
from perception.training.checkpoint import inference_model, save
from perception.training.metrics import Metrics, match, ratio
from perception.training.motion import MotionScores, distribution, episode_ci, targets
from perception.training.progress import Progress, sync

from .vision import preview


def dataset(c, split, base, state, p):
    ds = WindowDataset(c.input("dataset").parent, split, base["size"])
    if ds.hash != state["identity"]["dataset_hash"] or ds.profile != p or not is_web(p):
        raise ValueError("frozen detector and web observations must match")
    seeds = set()
    for raw in ds.checked("episodes.jsonl").read_text().splitlines():
        row = json.loads(raw)
        if row["seed"] in seeds:
            raise ValueError("overlapping episodes")
        seeds.add(row["seed"])
    if not ds.episodes or any(e["split"] != split for e in ds.episodes):
        raise ValueError("missing or wrong split")
    return ds


def predictor(model, p, base, state, ds, device):
    cfg = state["inference"]
    if not cfg.get("calibrated"):
        raise ValueError("freeze thresholds on validation first")
    return Predictor(
        model,
        p,
        base["size"],
        device,
        cfg["threshold"],
        base["ui_threshold"],
        calibrated=True,
        source_size=ds.manifest["board_size"],
        refine=False,
        panel="web",
        digit_weights=cfg.get("digit_weights"),
        confidence_map=cfg.get("confidence_map"),
    )


def frames(c, s, ds, detector, head, pulse, stage):
    device = s["inference_device"] if stage == "evaluate" else "cpu"
    total = sum(ep["frames"] for ep in ds.episodes)
    done = 0
    for ep in ds.episodes:
        if c.stopping():
            raise InterruptedError
        labels = replay_frames(ds, ep, s)
        ends = {i + 3 for i in ep["starts"]}
        length = 0
        for i, m in enumerate(labels):
            if c.stopping():
                raise InterruptedError
            start = time.perf_counter()
            region, data = ds.frame(ep, i)
            if m["tick"] != data["tick"] or m["frame_index"] != i:
                raise ValueError("frame alignment")
            if (
                i == 0
                or (i - 1 in ends and i not in ends)
                or m["tick"] - labels[i - 1]["tick"] != s["stride"]
            ):
                detector.stream.reset()
                history = History(s, ds.profile)
                length = 0
            length += 1
            a = time.perf_counter()
            obs = detector.from_regions(region, m["timestamp"], ep["episode_id"])
            b = time.perf_counter()
            observed = history.update(
                region.board,
                obs["objects"],
                m["timestamp"],
                pixels=s["train"] or head is not None,
            )
            if head is not None:
                infer(head, s, observed, device)
            sync(device)
            t = time.perf_counter()
            timings = dict(
                detector.timings,
                read=a - start,
                detector=b - a,
                motion=t - b,
                region_to_state=t - a,
                total=t - start,
            )
            done += 1
            pulse.send(phase=stage)
            c.progress("motion_" + stage, done, total, "frames")
            if i in ends:
                if length < 4:
                    raise ValueError("missing window context")
                yield region, m, obs, observed, length, timings, done


def collect(c, s, ds, detector, pulse):
    patches = []
    columns = []
    labels = []
    n = 0
    for _, m, obs, observed, _, _, _ in frames(
        c, s, ds, detector, None, pulse, "collect"
    ):
        gt = [o for o in m["objects"] if o["visible_fraction"] > 0]
        for i, j in match(gt, obs["objects"], 0.025, ds.profile):
            a = observed[j]
            if len(a.chips) != s["history"]:
                continue
            angle, y, valid = targets(gt[i], s)
            if not a.orientation:
                for k in [2, 3, 6]:
                    valid[k] = False
            if not any(valid):
                continue
            patches.append(a.chips)
            columns.append(a.features)
            labels.append((angle, y, valid))
            n += 1
            if n > s["max_objects"]:
                raise ValueError("motion pilot memory budget")
    if n < s["batch"]:
        raise ValueError("insufficient matched tracks")
    angle, target, valid = zip(*labels)
    return (
        torch.from_numpy(np.stack(patches)),
        torch.from_numpy(np.stack(columns)),
        torch.tensor(angle, dtype=torch.float32).view(-1, 1),
        torch.tensor(target, dtype=torch.float32),
        torch.tensor(valid, dtype=torch.bool),
    )


def fit(c, s, train, pulse, identity):
    device = s["fit_device"]
    net = MotionHead(s).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=s["lr"], weight_decay=s["decay"])
    n = len(train[0])
    step = 0
    for epoch in range(1, s["epochs"] + 1):
        start = time.perf_counter()
        losses = []
        for idx in torch.randperm(n).split(s["batch"]):
            if c.stopping():
                raise InterruptedError
            x, g, angles, y, valid = [arr[idx].to(device) for arr in train]
            optimizer.zero_grad(set_to_none=True)
            loss, parts = masked_loss(net(x, g), angles, y, valid, s)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(
                net.parameters(), s["grad_clip"], error_if_nonfinite=True
            )
            optimizer.step()
            losses.append(
                torch.cat(
                    [loss.detach().view(1), grad.detach().view(1), parts.detach()]
                )
            )
            step += 1
            pulse.send(phase="motion_fit", epoch=epoch - 1, step=step)
        averages = torch.stack(losses).mean(0).cpu().tolist()
        if not np.isfinite(averages).all():
            raise FloatingPointError("nonfinite motion loss")
        row = dict(
            zip(
                (
                    "loss",
                    "grad_norm",
                    "angle_loss",
                    "vx_loss",
                    "vy_loss",
                    "omega_loss",
                    "ax_loss",
                    "ay_loss",
                    "alpha_loss",
                ),
                averages,
            )
        )
        row.update(epoch=epoch, step=step, samples_s=n / (time.perf_counter() - start))
        with (c.path / "epochs.jsonl").open("a") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
        pulse.send(force=True, phase="motion_fit", **row)
        c.progress("motion_fit", epoch, s["epochs"], "epochs", force=True, **row)
    state = dict(model=net.cpu().state_dict(), identity=identity, step=step, settings=s)
    path = c.path / "motion.weights.pt"
    save(path, state)
    c.output("motion-model", path.name)
    c.output("metrics", "epochs.jsonl")
    check = torch.load(path, map_location="cpu", weights_only=True)
    restored = MotionHead(s)
    restored.load_state_dict(check["model"])
    return restored.to(s["inference_device"]).eval(), dict(
        train_samples=n,
        step=step,
        train_support=train[-1].sum(0).tolist(),
        motion_sha256=digest(path),
        last=row,
    )


def summarize_episode(name, metrics, dynamics):
    report = metrics.report()
    row = dict(
        episode=name,
        f1=report["f1"],
        center_px=report["errors"].get("center_distance_px", {}).get("mae"),
        small_recall=report["group_recall"]["small"],
    )
    for method, measurements in dynamics.report()["fields"].items():
        for field, values in measurements.items():
            row[method + "_" + field] = values["mae"]
    return row


def evaluate(c, s, ds, detector, head, pulse, study, training, stream):
    p = ds.profile
    by_distance = [Metrics(p, x) for x in (0.01, 0.025, 0.05)]
    total = MotionScores(p)
    episode = None
    one = dynamics = None
    summary = []
    timing = defaultdict(list)
    warmup = []
    worst = []
    method = "direct" if s["train"] else study["experiment"].get("method", "cnn")
    ui = Counter()
    eligible = Counter()
    coverage = Counter()
    for region, m, obs, observed, length, times, done in frames(
        c, s, ds, detector, head, pulse, "evaluate"
    ):
        if episode != m["episode_id"]:
            if episode:
                summary.append(summarize_episode(episode, one, dynamics))
            episode = m["episode_id"]
            one = Metrics(p, 0.025)
            dynamics = MotionScores(p)
        if length == 4:
            for metric in [one, *by_distance]:
                metric.last = {}
        if done > s["warmup"]:
            for k, v in times.items():
                timing[k].append(v * 1000)
        else:
            warmup.append(times["region_to_state"] * 1000)
        for metric in [one, *by_distance]:
            metric.add(m, obs, ds.geometry)
        for k in ("current_type", "next_type", "score", "can_drop", "gameplay_state"):
            target = m["ui"].get(k)
            if target is not None:
                eligible[k] += 1
                ui[k] += int(detector.cnn_ui.get(k) == target)
        common = length >= 8
        dynamics.add(m, obs, observed, common)
        records = total.add(m, obs, observed, common)
        coverage.update(
            visible=len(records),
            tracks=len(observed),
            windows=1,
            deleted=len(m["removed_ids"]),
            ambiguous=sum(not o["angle_visible"] for o in m["objects"]),
        )
        severity = len(records) + len(observed) - 2 * sum(q["matched"] for q in records)
        if len(worst) < s["examples"] or severity > worst[-1][0]:
            by_id = {r["id"]: r["gt"] for r in records}
            labels = [by_id.get(o["entity_id"], {}) for o in m["objects"]]
            estimates = [a.estimates.get(method, {}) for a in observed]
            worst = sorted(
                worst + [(severity, region, m, obs, (labels, estimates))],
                key=lambda x: -x[0],
            )[: s["examples"]]
        raw = dict(
            episode=episode,
            seed=m["seed"],
            frame=m["frame_index"],
            tick=m["tick"],
            timestamp=m["timestamp"],
            length=length,
            removed=m["removed_ids"],
            samples=records,
            latency_ms={k: v * 1000 for k, v in times.items()},
        )
        stream.write(json.dumps(raw, allow_nan=False) + "\n")
    if not episode:
        raise ValueError("empty validation")
    summary.append(summarize_episode(episode, one, dynamics))
    for i, (_, region, m, obs, marks) in enumerate(worst):
        path = c.path / f"motion-{i}"
        preview(path, region, m, obs, p, kinematics=marks)
        for kind, ext in (("board", ".png"), ("labels", ".json")):
            c.output(kind, path.name + ext, shared=True)
    metrics = [a.report() for a in by_distance]
    point = metrics[1]
    timing = {k: distribution(v) for k, v in timing.items()}
    motion = total.report()
    ci = episode_ci(
        summary, study["seeds"]["perception"], study["selection"]["bootstrap"]
    )
    exp = study["experiment"]
    full = dict(
        metrics=metrics,
        settings=dict(threshold=detector.threshold, calibrated=True),
        cnn={k: ratio(ui[k], n) for k, n in eligible.items()},
        template=point["ui_accuracy"],
        input_size=list(ds.geometry.size),
        split=exp["split"],
        distortion="clean",
        motion=motion,
        motion_settings=s,
        training=training,
        timing_ms=timing,
        warmup_ms=distribution(warmup),
        episode_ci=ci,
        episodes=summary,
        observations=coverage,
        source_authority="stored web ROI",
        unavailable={
            "capture": "offline crops",
            "queue": "no live camera",
            "transfer": "local packed array",
            "blur": "not annotated",
            "occlusion": "visible fraction only measures clipping",
        },
    )
    write_json(c.path / "vision.json", full)
    c.output("vision-report", "vision.json", shared=True)
    fields = motion["fields"].get(method, {})
    measure = {k + "_mae": v["mae"] for k, v in fields.items()}
    center = point["errors"]["center_distance_px"]["mae"]
    gate = study["selection"]
    result = dict(
        device=s["inference_device"],
        split=exp["split"],
        frames=point["frames"],
        episodes=len(summary),
        objects=point["objects"],
        f1=point["f1"],
        precision=point["precision"],
        recall=point["recall"],
        small_recall=point["group_recall"]["small"],
        center_px=center,
        id_switches=point["id_switches"],
        ece=point["ece"],
        coverage=fields.get("vx", {}).get("coverage"),
        count_mae=motion["count_mae"],
        detection_pass=bool(
            point["f1"] >= gate["minimum_f1"]
            and (point["group_recall"]["small"] or 0) >= gate["small_recall"]
            and center <= gate["center_px"]
        ),
        common_windows=motion["common_windows"],
        train_samples=training.get("train_samples", 0),
        **{k + "_ms": timing["region_to_state"][k] for k in ("p50", "p95", "p99")},
        **measure,
    )
    return result


def run(c):
    study = c.options["study"]
    exp = study["experiment"]
    s = exp["motion"]
    if s["train"] and exp["split"] != "val":
        raise ValueError("never train on a locked comparison")
    device = "mps" if "mps" in (s["fit_device"], s["inference_device"]) else "cpu"
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if device == "mps":
        if not c.req.resources.gpu_slots or not torch.backends.mps.is_available():
            raise RuntimeError("missing accelerator reservation")
        torch.mps.set_per_process_memory_fraction(0.4)
    torch.manual_seed(study["seeds"]["perception"])
    pulse = Progress(c.path, device)
    pulse.send(force=True)
    training = {}
    if exp["split"] == "test_locked":
        from .holdout import frozen

        model, p, state, ds, head = frozen(c, exp)
        training = dict(
            train_samples=0, frozen=exp["frozen"], evaluation_dataset=ds.hash
        )
    else:
        model, p, state = inference_model(c.input("checkpoint"), "cpu")
        ds = dataset(c, exp["split"], state["baseline"], state, p)
        head = None
    base = state["baseline"]
    if s["train"]:
        info = dict(
            dataset=ds.hash,
            detector=digest(c.input("checkpoint")),
            schema="motion-patches-v1",
        )
        source = dataset(c, "train", base, state, p)
        samples = collect(
            c, s, source, predictor(model, p, base, state, source, "cpu"), pulse
        )
        head, training = fit(c, s, samples, pulse, info)
        del samples, source
    target = s["inference_device"]
    detector = predictor(model.to(target), p, base, state, ds, target)
    name = "motion-samples.jsonl.gz"
    with gzip.open(c.path / name, "wt", encoding="utf8", compresslevel=3) as stream:
        result = evaluate(c, s, ds, detector, head, pulse, study, training, stream)
    c.output("motion-samples", name)
    pulse.send(force=True, phase="complete")
    return result
