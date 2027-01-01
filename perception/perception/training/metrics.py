from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment


def match(gt, pred, threshold, profile, *, require_type=True):
    if not gt or not pred:
        return []
    a = [[o["x"] / profile.width, o["y"] / profile.height] for o in gt]
    b = [o["center_xy"] for o in pred]
    distance = np.linalg.norm(np.array(a)[:, None] - np.array(b)[None, :], axis=-1)
    legal = distance <= threshold
    if require_type:
        legal &= np.array([o["type_id"] for o in gt])[:, None] == [
            o["type_id"] for o in pred
        ]
    cost = np.where(legal, distance, (min(distance.shape) + 1) * (threshold + 1))
    return [(i, j) for i, j in zip(*linear_sum_assignment(cost)) if legal[i, j]]


def ratio(a, b):
    return None if not b else float(a / b)


class Metrics:
    def __init__(self, profile, threshold, small=0.05, velocity_tolerance=0.5):
        self.velocity_tolerance = velocity_tolerance
        self.types = defaultdict(Counter)
        self.p, self.threshold, self.small = profile, threshold, small
        self.counts, self.errors = Counter(), defaultdict(lambda: np.zeros(3))
        self.bins = np.zeros((10, 3))
        self.confusion = defaultdict(Counter)
        self.last, self.episode = {}, None

    def error(self, name, values):
        a = np.atleast_1d(values)
        self.errors[name] += [a.size, abs(a).sum(), (a * a).sum()]

    def add(self, meta, obs, geometry):
        gt = [o for o in meta["objects"] if o["visible_fraction"] > 0]
        pred = obs["objects"]
        pairs = match(gt, pred, self.threshold, self.p)
        c = self.counts
        localized = match(gt, pred, self.threshold, self.p, require_type=False)
        for i, j in localized:
            self.types[str(gt[i]["type_id"])][str(pred[j]["type_id"])] += 1
        for i in set(range(len(gt))) - {i for i, _ in localized}:
            self.types[str(gt[i]["type_id"])]["miss"] += 1
        for j in set(range(len(pred))) - {j for _, j in localized}:
            self.types["extra"][str(pred[j]["type_id"])] += 1
        c.update(
            loc=len(localized),
            ready=int(obs["validity"].get("policy_ready", False)),
            can_ready=int(
                meta["ui"].get("can_drop") is True
                and obs["validity"].get("policy_ready", False)
            ),
            ready_total=int(meta["ui"].get("can_drop") is True),
            overflow=int(obs["validity"].get("overflow", False)),
            gt=len(gt),
            pred=len(pred),
            tp=len(pairs),
            frames=1,
            low=int(obs["validity"]["low_confidence"]),
        )
        matched_pred = {j for _, j in pairs}
        for j, o in enumerate(pred):
            confidence = o["confidence"]
            self.bins[min(9, int(confidence * 10))] += [
                1,
                confidence,
                j in matched_pred,
            ]
            c[f"pred_{o['type_id']}"] += 1
        for o in gt:
            c[f"gt_{o['type_id']}"] += 1
        tags = meta.get("provenance", {})

        def groups(o):
            names = ["small" if o["radius"] / self.p.width <= self.small else "large"]
            if o["visible_fraction"] < 0.9:
                names.append("occluded")
            if len(gt) >= 20:
                names.append("dense")
            for key in ("pre_merge", "post_merge", "near_terminal"):
                if tags.get(key):
                    names.append(key)
            return names

        for o in gt:
            for group in groups(o):
                c["total_" + group] += 1
        if meta["episode_id"] != self.episode:
            self.episode, self.last = meta["episode_id"], {}
        current = {}
        for i, j in pairs:
            o, q = gt[i], pred[j]
            for group in groups(o):
                c["hit_" + group] += 1
            c[f"tp_{o['type_id']}"] += 1
            d = np.array(q["center_xy"]) - [
                o["x"] / self.p.width,
                o["y"] / self.p.height,
            ]
            self.error("center_normalized", d)
            pixels = d * np.array(geometry.box[2:])
            self.error("center_px", pixels)
            self.error("center_distance_px", np.linalg.norm(pixels))
            self.error("center_world", d * np.array([self.p.width, self.p.height]))
            radius_error = q["radius_normalized"] * self.p.width - o["radius"]
            self.error("radius_m", radius_error)
            self.error("radius_relative", radius_error / o["radius"])
            if o["vx"] is not None and o.get("regression_valid", True):
                speed = np.hypot(o["vx"], o["vy"])
                band = "static" if speed < 0.1 else ("fast" if speed >= 2 else "moving")
                c["velocity_targets"] += 1
                for key in ("velocity_xy", "cnn_velocity_xy", "tracking_velocity_xy"):
                    if q.get(key) is None:
                        c[key + "_unknown"] += 1
                        continue
                    vector = np.asarray(q[key])
                    error = vector - [o["vx"], o["vy"]]
                    self.error(key + "_m_s", error)
                    self.error(key + "_normalized", error / self.p.velocity_reference)
                    self.error(key + "_vx", error[0])
                    self.error(key + "_vy", error[1])
                    self.error(key + "_" + band, error)
                    for group in ("pre_merge", "post_merge", "occluded"):
                        if tags.get(group) or (
                            group == "occluded" and o["visible_fraction"] < 0.9
                        ):
                            self.error(key + "_" + group, error)
                    c[key + "_valid"] += 1
                    c[key + "_within"] += int(
                        np.linalg.norm(error) <= self.velocity_tolerance
                    )
                    if band == "static":
                        c[key + "_stationary"] += 1
                        c[key + "_false_moving"] += int(
                            np.linalg.norm(vector) > self.velocity_tolerance
                        )
            if q["omega_valid"] and o["omega"] is not None:
                self.error("omega_rad_s", q["omega"] - o["omega"])
            entity = o["entity_id"]
            if entity in self.last and self.last[entity] != q["track_id"]:
                c["id_switch"] += 1
            current[entity] = q["track_id"]
        # Optional frame annotations: new result ID and the two consumed parent IDs.
        for event in tags.get("merges", []):
            result = event.get("result_id")
            if result is None or result < 0:
                continue
            c["merge_births"] += 1
            parents = {self.last.get(entity) for entity in event.get("parents", [])}
            c["merge_track_failures"] += int(
                result not in current or current[result] in parents
            )
        if tags.get("post_merge") and self.last and "merges" not in tags:
            # For clips without event IDs count observed new detections separately.
            old_ids = set(self.last.values())
            for entity, track in current.items():
                if entity not in self.last:
                    c["post_merge_new"] += 1
                    c["post_merge_reused"] += int(track in old_ids)
        self.last = current
        a, b = meta["ui"].get("drop_x"), obs["global"].get("drop_x")
        if a is not None and b is not None:
            self.error("drop_x_normalized", b - a)
            self.error("drop_x_world", (b - a) * self.p.width)
        for key in (
            "current_type",
            "next_type",
            "score",
            "gameplay_state",
            "can_drop",
            "cooldown_seconds",
            "danger_ratio",
        ):
            a, b = meta["ui"].get(key), obs["global"].get(key)
            if a is None:
                continue
            c["ui_" + key] += 1
            c["ok_" + key] += int(a == b)
            c["unknown_" + key] += int(b is None or b == "unknown")
            if key == "gameplay_state":
                self.confusion[str(a)][str(b)] += 1
            if key == "score" and b is not None:
                self.error("score", b - a)

    def report(self):
        c = self.counts
        return dict(
            distance_threshold=self.threshold,
            frames=c["frames"],
            objects=c["gt"],
            predictions=c["pred"],
            matched=c["tp"],
            localization_f1=ratio(2 * c["loc"], c["gt"] + c["pred"]),
            localization_precision=ratio(c["loc"], c["pred"]),
            localization_recall=ratio(c["loc"], c["gt"]),
            class_confusion=dict(self.types),
            class_support={k: c[f"gt_{k}"] for k in self.p.type_ids},
            precision=ratio(c["tp"], c["pred"]),
            recall=ratio(c["tp"], c["gt"]),
            f1=ratio(2 * c["tp"], c["gt"] + c["pred"]),
            class_f1={
                k: ratio(2 * c[f"tp_{k}"], c[f"gt_{k}"] + c[f"pred_{k}"])
                for k in self.p.type_ids
            },
            group_recall={
                k: ratio(c["hit_" + k], c["total_" + k])
                for k in (
                    "small",
                    "large",
                    "dense",
                    "occluded",
                    "pre_merge",
                    "post_merge",
                    "near_terminal",
                )
            },
            errors={
                k: dict(n=int(n), mae=a / n, rmse=(s / n) ** 0.5)
                for k, (n, a, s) in self.errors.items()
            },
            ui_accuracy={k: ratio(c["ok_" + k], v) for k, v in self._ui()},
            ui_unknown={k: ratio(c["unknown_" + k], v) for k, v in self._ui()},
            ui_support=dict(self._ui()),
            velocity_tolerance=self.velocity_tolerance,
            velocity_stats={
                k: dict(
                    unknown=ratio(c[k + "_unknown"], c["velocity_targets"]),
                    within=ratio(c[k + "_within"], c[k + "_valid"]),
                    stationary_false_motion=ratio(
                        c[k + "_false_moving"], c[k + "_stationary"]
                    ),
                )
                for k in ("velocity_xy", "cnn_velocity_xy", "tracking_velocity_xy")
            },
            post_merge_track_reuse=ratio(c["post_merge_reused"], c["post_merge_new"]),
            overflow_rate=ratio(c["overflow"], c["frames"]),
            policy_ready_rate=ratio(c["ready"], c["frames"]),
            policy_ready_when_can_drop=ratio(c["can_ready"], c["ready_total"]),
            calibration_bins=[
                dict(n=int(n), confidence=ratio(s, n), accuracy=ratio(h, n))
                for n, s, h in self.bins
            ],
            state_confusion=dict(self.confusion),
            id_switches=c["id_switch"],
            merge_track_failure_rate=ratio(
                c["merge_track_failures"], c["merge_births"]
            ),
            low_confidence_rate=ratio(c["low"], c["frames"]),
            ece=ratio(sum(abs(conf - hits) for _, conf, hits in self.bins), c["pred"]),
        )

    def _ui(self):
        return [
            (k, self.counts["ui_" + k])
            for k in (
                "current_type",
                "next_type",
                "score",
                "gameplay_state",
                "can_drop",
                "cooldown_seconds",
                "danger_ratio",
            )
        ]
