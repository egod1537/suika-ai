import numpy as np
from scipy.optimize import linear_sum_assignment


class Tracker:
    def __init__(self, profile, horizon=0.20):
        self.scale = np.array([profile.width, profile.height])
        self.tracks = {}
        self.next_id = 1
        self.horizon = horizon

    def update(self, objects, t):
        self.tracks = {
            i: v for i, v in self.tracks.items() if 0 < t - v[1] <= self.horizon
        }
        ids = list(self.tracks)
        cost = np.full((len(ids), len(objects)), 1.0e6)
        for row, track in enumerate(ids):
            old, then, velocity = self.tracks[track]
            predicted = self.scale * old["center_xy"] + velocity * (t - then)
            for col, new in enumerate(objects):
                if old["type_id"] != new["type_id"]:
                    continue
                radius = self.scale[0] * max(old["radius_normalized"], 0.01)
                dr = (
                    abs(old["radius_normalized"] - new["radius_normalized"])
                    * self.scale[0]
                    / radius
                )
                distance = np.linalg.norm(self.scale * new["center_xy"] - predicted)
                if dr < 0.65 and distance <= 0.5 * radius + 12 * (t - then):
                    cost[row, col] = distance / radius + dr
        matched = {
            col: ids[row]
            for row, col in zip(*linear_sum_assignment(cost))
            if cost[row, col] < 1.0e6
        }
        for col, obj in enumerate(objects):
            obj["cnn_velocity_xy"] = obj["velocity_xy"]
            track = matched.get(col)
            if track is None:
                track = self.next_id
                self.next_id += 1
                velocity = np.zeros(2)
                obj["tracking_velocity_xy"] = None
            else:
                old, then, _ = self.tracks[track]
                velocity = (
                    self.scale
                    * (np.array(obj["center_xy"]) - old["center_xy"])
                    / (t - then)
                )
                obj["velocity_xy"] = obj["tracking_velocity_xy"] = velocity.tolist()
            obj["track_id"] = track
            self.tracks[track] = obj.copy(), t, velocity
        return objects
