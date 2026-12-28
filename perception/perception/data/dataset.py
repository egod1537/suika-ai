from bisect import bisect_right
from collections import OrderedDict
from pathlib import Path
import json
import random
import numpy as np
from torch.utils.data import Dataset
from .schemas import digest
from .transforms import Geometry, inputs, reflect
from ..contracts import Label, Profile, SCHEMA


class WindowDataset(Dataset):
    def __init__(self, root, split, size, augment=False):
        self.root = Path(root)
        self.hash = digest(self.root/"manifest.json")
        self.manifest = json.loads((self.root/"manifest.json").read_text())
        if self.manifest["schema"] != SCHEMA:
            raise ValueError("dataset schema mismatch")
        self.profile = Profile(**self.manifest["profile"])
        self.geometry = Geometry(self.profile, tuple(size))
        self.augment = augment
        self.cache = OrderedDict()
        ids = set(json.loads(self.checked(f"splits/{split}.json").read_text()))
        self.episodes, self.ends = [], []
        with self.checked("episodes.jsonl").open() as f:
            for line in f:
                ep = json.loads(line)
                if ep["episode_id"] in ids:
                    self.episodes.append(ep)
                    self.ends.append((self.ends[-1] if self.ends else 0)+max(0, ep["frames"]-3))

    def checked(self, name):
        path = self.root/name
        if digest(path) != self.manifest["checksums"][name]:
            raise ValueError(f"dataset checksum mismatch: {name}")
        return path

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def frame(self, ep, i):
        for name, count in ep["shards"]:
            if i < count:
                if name not in self.cache:
                    if len(self.cache) >= 2:
                        self.cache.popitem(last=False)
                    with np.load(self.checked(name), allow_pickle=False) as z:
                        self.cache[name] = z["frames"], json.loads(z["labels"].item())
                self.cache.move_to_end(name)
                frames, metadata = self.cache[name]
                return frames[i], metadata[i]
            i -= count
        raise IndexError(i)

    def raw(self, i):
        if i < 0 or i >= len(self):
            raise IndexError(i)
        j = bisect_right(self.ends, i)
        ep = self.episodes[j]
        start = i-(self.ends[j-1] if j else 0)
        return [self.frame(ep, k) for k in range(start, start+4)]

    def __getitem__(self, i):
        from ..models.loss import targets
        window = self.raw(i)
        frames, meta = zip(*window)
        last = meta[-1]
        objects = [Label(**o) for o in last["objects"]]
        ui = dict(last["ui"])
        flip = self.augment and random.random() < .5
        if flip:
            objects = [reflect(o, self.profile.width) for o in objects]
            if ui.get("drop_x") is not None:
                ui["drop_x"] = 1-ui["drop_x"]
        x = inputs(frames, [m["timestamp"] for m in meta], self.geometry, flip,
                   random.uniform(.87, 1.12) if self.augment else 1.)
        return x, targets(objects, ui, self.geometry)
