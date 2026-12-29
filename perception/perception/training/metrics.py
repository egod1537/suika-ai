from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment


def match(gt, pred, threshold, profile):
    if not gt or not pred:
        return []
    a = [[o["x"] / profile.width, o["y"] / profile.height] for o in gt]
    b = [o["center_xy"] for o in pred]
    distance = np.linalg.norm(np.array(a)[:, None] - np.array(b)[None, :], axis=-1)
    legal = (
        np.array([o["type_id"] for o in gt])[:, None] == [o["type_id"] for o in pred]
    ) & (distance <= threshold)
    cost = np.where(legal, distance, (min(distance.shape) + 1) * (threshold + 1))
    return [(i, j) for i, j in zip(*linear_sum_assignment(cost)) if legal[i, j]]


def ratio(a, b):
    return None if not b else float(a / b)


class Metrics:
    def __init__(self, profile, threshold, small=0.05):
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
        c.update(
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
            if o["visible_fraction"] < 1:
                names.append("occluded")
            if len(gt) >= 32:
                names.append("dense")
            if tags.get("post_merge"):
                names.append("post_merge")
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
            self.error("center_px", d * np.array(geometry.box[2:]))
            radius_error = q["radius_normalized"] * self.p.width - o["radius"]
            self.error("radius_m", radius_error)
            self.error("radius_relative", radius_error / o["radius"])
            if o["vx"] is not None:
                for key in ("velocity_xy", "cnn_velocity_xy", "tracking_velocity_xy"):
                    if q.get(key) is not None:
                        self.error(key + "_m_s", np.array(q[key]) - [o["vx"], o["vy"]])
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
        self.last = current
        for key in ("current_type", "next_type", "score", "gameplay_state"):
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
            precision=ratio(c["tp"], c["pred"]),
            recall=ratio(c["tp"], c["gt"]),
            f1=ratio(2 * c["tp"], c["gt"] + c["pred"]),
            class_f1={
                k: ratio(2 * c[f"tp_{k}"], c[f"gt_{k}"] + c[f"pred_{k}"])
                for k in self.p.type_ids
            },
            group_recall={
                k: ratio(c["hit_" + k], c["total_" + k])
                for k in ("small", "large", "dense", "occluded", "post_merge")
            },
            errors={
                k: dict(n=int(n), mae=a / n, rmse=(s / n) ** 0.5)
                for k, (n, a, s) in self.errors.items()
            },
            ui_accuracy={k: ratio(c["ok_" + k], v) for k, v in self._ui()},
            ui_unknown={k: ratio(c["unknown_" + k], v) for k, v in self._ui()},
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
            for k in ("current_type", "next_type", "score", "gameplay_state")
        ]
