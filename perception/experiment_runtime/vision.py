"""Seal validation-only inference settings and score bounded RGB clips."""

import io
import time
from collections import Counter, defaultdict
from copy import deepcopy

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from perception.data.dataset import WindowDataset
from perception.data.regions import Regions
from perception.data.schemas import digest, write_json
from perception.inference.predictor import Predictor
from perception.inference.web_panel import is_web
from perception.models.tracker import Tracker
from perception.training.checkpoint import inference_model, save
from perception.training.metrics import Metrics, match

from .worker import read

THRESHOLDS = (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65)


def stress(frame, kind):
    def transform(rgb):
        im = Image.fromarray(rgb)
        if kind == "blur":
            im = im.filter(ImageFilter.GaussianBlur(1.25))
        elif kind == "contrast":
            im = ImageEnhance.Color(ImageEnhance.Brightness(im).enhance(0.75)).enhance(
                0.7
            )
        elif kind == "jpeg":
            f = io.BytesIO()
            im.save(f, format="JPEG", quality=43)
            f.seek(0)
            im = Image.open(f).convert("RGB")
        elif kind == "occlusion" and im.width > 200:
            ImageDraw.Draw(im).rectangle(
                (im.width * 0.28, im.height * 0.5, im.width * 0.43, im.height * 0.9),
                fill=(18, 27, 39),
            )
        return np.asarray(im)

    return Regions(transform(frame.board), np.stack([transform(q) for q in frame.ui]))


def monotone(bins):
    # Weighted pool adjacent violators on ten validation bins.
    pooled = []
    for i, b in enumerate(bins):
        n = b["n"]
        pooled.append([i, i, (b["accuracy"] or 0.0) * n + (i + 0.5) / 10, n + 1])
        while (
            len(pooled) > 1
            and pooled[-2][2] / pooled[-2][3] > pooled[-1][2] / pooled[-1][3]
        ):
            right = pooled.pop()
            left = pooled[-1]
            left[1] = i
            left[2] += right[2]
            left[3] += right[3]
    return [s / n for i, j, s, n in pooled for _ in range(i, j + 1)]


def preview(path, frame, meta, obs, p, *, kinematics=None):
    # A bounded analytic SVG-equivalent raster with two independently toggleable layers.
    h, w = frame.board.shape[:2]
    scale = min(1.0, 448 / h, 312 / w)
    size = (round(w * scale), round(h * scale))
    im = Image.fromarray(frame.board).resize(size, Image.Resampling.BILINEAR)
    im.save(path.with_suffix(".png"))

    def row(x, y, r, k, vx, vy, conf=None):
        return dict(x=x, y=y, r=r, type=int(k), vx=vx, vy=vy, confidence=conf)

    truth = [
        row(
            a["x"] / p.width,
            a["y"] / p.height,
            a["radius"] / p.width,
            a["type_id"],
            a.get("vx"),
            a.get("vy"),
        )
        for a in meta["objects"]
    ]
    pred = [
        row(
            *o["center_xy"],
            o["radius_normalized"],
            o["type_id"],
            *(o["velocity_xy"] or [None, None]),
            o["confidence"],
        )
        for o in obs["objects"]
    ]
    if kinematics is not None:
        for marks, values in zip((truth, pred), kinematics, strict=True):
            for marker, fields in zip(marks, values, strict=True):
                for key in ("vx", "vy", "theta", "omega", "ax", "ay", "alpha"):
                    marker[key] = fields.get(key)
    write_json(
        path.with_suffix(".json"),
        dict(
            episode=meta["episode_id"],
            frame=meta["frame_index"],
            time=meta["timestamp"],
            gt=truth,
            predictions=pred,
            width=p.width,
            height=p.height,
            size=size,
            source="Classic web canvas"
            if is_web(p)
            else "independent instrument display",
        ),
    )
    both = Image.new("RGB", (2 * size[0], size[1] + 28), (11, 21, 31))
    draw = ImageDraw.Draw(both)
    for idx, rows in enumerate((truth, pred)):
        l = idx * size[0]
        both.paste(im, (l, 28))
        draw.text(
            (l + 4, 6),
            ("GT" if not idx else "Predicted") + f"   {len(rows)} objects",
            (235, 242, 255),
        )
        for o in rows:
            x = l + o["x"] * size[0]
            y = 28 + (1 - o["y"]) * size[1]
            color = (255, 255, 245) if not idx else (149, 255, 215)
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=color)
            draw.text(
                (x + 3, y - 8),
                str(o["type"]),
                fill=color,
                stroke_width=1,
                stroke_fill=(0, 0, 0),
            )
            if o["vx"] is not None:
                draw.line((x, y, x + o["vx"] * 3, y - o["vy"] * 3), fill=color, width=2)
    both.save(path.with_name(path.name + "-comparison.png"))


def recorded(c, ds, predictor, kind, limit):
    folder = c.path / ("predictions-" + kind)
    folder.mkdir(exist_ok=True)
    last = None
    for i in range(limit):
        if c.stopping():
            c.checkpoint("vision", dict(kind=kind, next=i))
            raise InterruptedError
        path = folder / f"{i:05}.json"
        window = ds.raw(i)
        meta = window[-1][1]
        if path.exists():
            last = None
            yield meta, read(path)
            continue
        new = last != (meta["episode_id"], meta["frame_index"] - 1)
        if new:
            predictor.stream.reset()
        last = meta["episode_id"], meta["frame_index"]
        for frame, m in window if new else window[-1:]:
            if kind != "clean":
                frame = stress(frame, kind)
            obs = predictor.from_regions(frame, m["timestamp"], meta["episode_id"])
        record = dict(obs=obs, cnn_ui=predictor.cnn_ui)
        write_json(path, record)
        c.progress("vision_" + kind, i + 1, limit, "windows")
        yield meta, record


def evaluate(c):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    start = time.perf_counter()
    split = c.options["split"]
    path = c.input("checkpoint")
    model, p, state = inference_model(path, "cpu")
    web = is_web(p)
    if web != bool(c.options.get("web_view")):
        raise ValueError("camera profile mismatch")
    base = state["baseline"]
    settings = state.get("inference", {})
    ds = WindowDataset(c.input("dataset").parent, split, base["size"])
    if ds.hash != state["identity"]["dataset_hash"] or p != ds.profile:
        raise ValueError("validation dataset mismatch")
    if split == "test" and not settings.get("calibrated"):
        raise ValueError("lock validation settings first")
    kind = c.options.get("distortion", "clean")
    calibrating = split == "val" and kind == "clean"
    digit_weights = settings.get("digit_weights")
    digit_fit = None
    if web and calibrating:
        from .score_fit import fit

        digit_weights, digit_fit = fit(c, base)
    gate = min(THRESHOLDS) if calibrating else settings["threshold"]
    predictor = Predictor(
        model,
        p,
        base["size"],
        "cpu",
        gate,
        base["ui_threshold"],
        calibrated=True,
        source_size=ds.manifest["board_size"],
        refine=not web,
        panel="web" if web else "template",
        digit_weights=digit_weights,
        confidence_map=settings.get("confidence_map"),
    )
    limit = min(len(ds), c.options.get("limit", len(ds)))
    if not limit:
        raise ValueError("empty split")
    records = recorded(c, ds, predictor, kind, limit)
    counts = defaultdict(Counter)
    total = Counter()
    panel = Counter()
    cnn = Counter()
    score_errors = []
    for meta, data in records:
        gt = [o for o in meta["objects"] if o["visible_fraction"] > 0]
        for threshold in THRESHOLDS if calibrating else [gate]:
            pred = [
                o
                for o in data["obs"]["objects"]
                if o["confidence"] >= threshold or "raw_confidence" in o
            ]
            counts[threshold].update(
                tp=len(match(gt, pred, 0.025, p)), gt=len(gt), pred=len(pred)
            )
        for k in ("current_type", "next_type", "score", "can_drop", "gameplay_state"):
            expected = meta["ui"].get(k)
            if expected is not None:
                total[k] += 1
                if k == "score" and data["obs"]["global"].get("score") is not None:
                    score_errors.append(abs(expected - data["obs"]["global"]["score"]))
                panel[k] += data["obs"]["global"].get(k) == expected
                cnn[k] += data["cnn_ui"].get(k) == expected
    scores = {q: 2 * v["tp"] / max(1, v["gt"] + v["pred"]) for q, v in counts.items()}
    threshold = max(scores, key=lambda q: (scores[q], -abs(q - 0.35)))
    by_distance = [Metrics(p, t) for t in (0.01, 0.025, 0.05)]
    raw = Metrics(p, 0.025)
    worst = []
    last = None
    residuals = defaultdict(list)
    rng = np.random.default_rng(913)
    population = Counter()
    extra_objects = []
    cursor_errors = []
    for i, (meta, data) in enumerate(recorded(c, ds, predictor, kind, limit)):
        if last != (meta["episode_id"], meta["frame_index"] - 1):
            tracker = Tracker(p)
            raw_tracker = Tracker(p)
            for metric in [raw, *by_distance]:
                metric.last = {}
        last = meta["episode_id"], meta["frame_index"]
        obs = data["obs"]
        objects = [
            q
            for q in obs["objects"]
            if q.get("raw_confidence", q["confidence"]) >= threshold
        ]
        for obj in objects:
            obj["velocity_xy"] = obj["cnn_velocity_xy"]
        original = deepcopy(objects)
        for obj in original:
            obj["center_xy"] = obj.get("cnn_center_xy", obj["center_xy"])
            obj["radius_normalized"] = obj.get(
                "cnn_radius_normalized", obj["radius_normalized"]
            )
        if obs["objects"] and not objects:
            obs["validity"].update(policy_ready=False, low_confidence=True)
        obs["objects"] = tracker.update(objects, meta["timestamp"])
        raw.add(
            meta,
            obs | dict(objects=raw_tracker.update(original, meta["timestamp"])),
            ds.geometry,
        )
        for metric in by_distance:
            metric.add(meta, obs, ds.geometry)
        gt = [o for o in meta["objects"] if o["visible_fraction"] > 0]
        pairs = match(gt, objects, 0.025, p)
        error = len(gt) + len(objects) - 2 * len(pairs)
        worst.append((error, len(gt), i))
        if calibrating:
            truth_x = meta["ui"].get("drop_x")
            obs_x = obs["global"].get("drop_x")
            if truth_x is not None and obs_x is not None:
                cursor_errors.append(float(obs_x - truth_x))
            localized = match(gt, objects, 0.025, p, require_type=False)
            misses = set(range(len(objects))) - {b for _, b in localized}
            for j in sorted(misses):
                o = objects[j]
                if len(extra_objects) < 512:
                    extra_objects.append(
                        [*o["center_xy"], o["type_id"], o["confidence"]]
                    )
            for a, b in localized:
                g, o = gt[a], objects[b]
                speed = np.hypot(g.get("vx") or 0.0, g.get("vy") or 0.0)
                band = "static" if speed < 0.1 else "moving" if speed < 2.0 else "fast"
                tag = (
                    ("small" if g["radius"] / p.width <= 0.05 else "large")
                    + ("-dense" if len(gt) >= 20 else "-sparse")
                    + ("-merge" if meta.get("provenance", {}).get("post_merge") else "")
                    + "-"
                    + band
                )
                population[tag] += 1
                slot = (
                    population[tag] - 1
                    if population[tag] <= 512
                    else int(rng.integers(population[tag]))
                )
                if slot < 512:
                    residuals[tag][slot : slot + 1] = [
                        [
                            o["center_xy"][0] - g["x"] / p.width,
                            o["center_xy"][1] - g["y"] / p.height,
                            *[
                                (v - u) / p.velocity_reference
                                if u is not None and v is not None
                                else None
                                for v, u in zip(
                                    o["velocity_xy"] or [None, None],
                                    [g.get("vx"), g.get("vy")],
                                )
                            ],
                            o["confidence"],
                        ]
                    ]
        if i % 16 == 0:
            c.progress("matching", i + 1, limit, "windows")
    reports = [m.report() for m in by_distance]
    middle = reports[1]
    if calibrating:
        # Calibration is locked here. No held-out or test labels are consulted.
        settings = dict(
            calibrated=bool(
                middle["f1"]
                and middle["f1"] >= 0.9
                and panel["can_drop"] == total["can_drop"] > 0
            ),
            refine=not web,
            panel="web" if web else "template",
            threshold=threshold,
            source_size=ds.manifest["board_size"],
            confidence_map=monotone(middle["calibration_bins"]),
        )
        if web and digit_weights is not None:
            settings["digit_weights"] = digit_weights
        save(c.path / "selected.weights.pt", state | dict(inference=settings))
        c.output("vision-model", "selected.weights.pt")
        write_json(
            c.path / "residuals.json",
            dict(
                format="validation-residuals-v2",
                split="validation",
                windows=limit,
                checkpoint=digest(path),
                calibrated=settings["calibrated"],
                population=dict(population),
                extra_objects=extra_objects,
                cursor_errors=cursor_errors,
                ui={k: dict(correct=panel[k], total=total[k]) for k in total},
                support=middle["class_support"],
                recall=middle["group_recall"],
                precision=middle["precision"],
                class_confusion=middle["class_confusion"],
                residuals=residuals,
                profile=p.profile_id,
                dataset=ds.hash,
                confidence_map=settings["confidence_map"],
            ),
        )
        c.output("noise-profile", "residuals.json")
    examples = [*sorted(worst, reverse=True)[:4], worst[len(worst) // 2], min(worst)]
    for number, (err, _, idx) in enumerate(examples):
        f, m = ds.raw(idx)[-1]
        obs = read(c.path / ("predictions-" + kind) / f"{idx:05}.json")["obs"]
        obs["objects"] = [
            o
            for o in obs["objects"]
            if o.get("raw_confidence", o["confidence"]) >= threshold
        ]
        name = f"sample-{number}"
        preview(c.path / name, f if kind == "clean" else stress(f, kind), m, obs, p)
        for suffix, role in (
            (".png", "board"),
            (".json", "labels"),
            ("-comparison.png", "comparison"),
        ):
            c.output(role, name + suffix, True)
    details = dict(
        metrics=reports,
        raw=raw.report(),
        distortion=kind,
        threshold_curve=scores,
        settings={k: v for k, v in settings.items() if k != "digit_weights"},
        digit_fit=digit_fit,
        panel={k: panel[k] / total[k] for k in total},
        template={} if web else {k: panel[k] / total[k] for k in total},
        cnn={k: cnn[k] / total[k] for k in total},
        input_size=base["size"],
        profile=p.profile_id,
        source_sha=digest(path),
        dataset=ds.hash,
        split=split,
    )
    write_json(c.path / "evaluation.json", details)
    c.output("vision-report", "evaluation.json", True)
    return dict(
        **{
            k: middle[k]
            for k in (
                "frames",
                "precision",
                "recall",
                "f1",
                "id_switches",
                "policy_ready_when_can_drop",
                "ece",
            )
        },
        threshold=threshold,
        calibrated=settings.get("calibrated"),
        seconds=time.perf_counter() - start,
        **{k + "_accuracy": v for k, v in details["panel"].items()},
        raw_f1=details["raw"]["f1"],
        score_mae=float(np.mean(score_errors)) if score_errors else None,
        score_coverage=len(score_errors) / max(1, total["score"]),
        small_recall=middle["group_recall"]["small"],
        split=split,
        distortion=kind,
        **{
            k: middle["errors"].get(k, {}).get("mae")
            for k in (
                "center_distance_px",
                "velocity_xy_m_s",
                "tracking_velocity_xy_m_s",
                "cnn_velocity_xy_m_s",
                "radius_m",
            )
        },
    )
