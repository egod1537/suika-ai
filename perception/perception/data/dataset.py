import json
import random
from bisect import bisect_right
from collections import OrderedDict
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from ..contracts import SCHEMA, SIM_SCHEMA, Label, Profile
from .augmentation import jitter
from .regions import unpack
from .schemas import digest
from .shards import read_array
from .transforms import Geometry, inputs, reflect
from .validate import checked, read_manifest


class WindowDataset(Dataset):
    def __init__(
        self,
        root,
        split,
        size,
        augment=False,
        *,
        cache_root=None,
        progress=None,
        bounded=False,
    ):
        self.root = Path(root)
        self.hash = digest(self.root / "manifest.json")
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        if split not in ("train", "val", "test"):
            raise ValueError("unknown split")
        self.packed = self.manifest["schema"] == SIM_SCHEMA
        if self.packed:
            self.manifest, self.storage_geometry = read_manifest(self.root)
        elif self.manifest["schema"] != SCHEMA:
            raise ValueError("dataset schema mismatch")
        if (
            (self.manifest.get("test_only") and (split != "test" or augment))
            or (self.manifest.get("decision_only") and (split != "val" or augment))
            or (
                self.manifest.get("replays")
                and (split == "test" or (split != "train" and augment))
            )
        ):
            raise ValueError("reserved evaluation observations")
        self.profile = Profile(**self.manifest["profile"])
        self.geometry = Geometry(self.profile, tuple(size))
        self.augment = augment
        self.augmentation_seed = None
        self.cache = OrderedDict()
        ids = set(json.loads(self.checked(f"splits/{split}.json").read_text()))
        self.episodes, self.ends = [], []
        with self.checked("episodes.jsonl").open() as f:
            for line in f:
                ep = json.loads(line)
                if ep["episode_id"] in ids:
                    self.episodes.append(ep)
                    self.ends.append(
                        (self.ends[-1] if self.ends else 0)
                        + ep.get("windows", max(0, ep["frames"] - 3))
                    )

        self.regions_cache = None
        if cache_root is not None and self.packed:
            from .cache import RegionCache

            self.regions_cache = RegionCache(self, split, cache_root, progress, bounded)
            self.cache.clear()

    def __getstate__(self):
        return {**vars(self), "cache": OrderedDict()}

    def checked(self, name):
        return checked(self.root, self.manifest, name)

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def frame(self, ep, i):
        for name, count in ep["shards"]:
            if i < count:
                if name not in self.cache:
                    if len(self.cache) >= 2:
                        self.cache.popitem(last=False)
                    if self.packed:
                        frames = (
                            None
                            if self.regions_cache is not None
                            else read_array(
                                self.checked(name), self.manifest["storage"]
                            )
                        )
                        self.cache[name] = (
                            frames,
                            json.loads(self.checked(ep["labels"]).read_bytes()),
                        )
                    else:
                        with np.load(self.checked(name), allow_pickle=False) as z:
                            self.cache[name] = (
                                z["frames"],
                                json.loads(z["labels"].item()),
                            )
                self.cache.move_to_end(name)
                frames, metadata = self.cache[name]
                if self.packed:
                    x = (
                        self.regions_cache.get(ep["index"], i)
                        if self.regions_cache is not None
                        else unpack(frames[i], self.storage_geometry)
                    )
                    m = metadata[i]
                    return x, {
                        **m,
                        "episode_id": ep["episode_id"],
                        "seed": ep["seed"],
                        "profile_id": self.profile.profile_id,
                    }
                return frames[i], metadata[i]
            i -= count
        raise IndexError(i)

    def raw(self, i):
        if i < 0 or i >= len(self):
            raise IndexError(i)
        j = bisect_right(self.ends, i)
        ep = self.episodes[j]
        start = i - (self.ends[j - 1] if j else 0)
        if self.packed:
            start = ep["starts"][start]
        return [self.frame(ep, k) for k in range(start, start + 4)]

    def __getitem__(self, i):
        if self.augmentation_seed is None or not self.augment:
            return self._item(i)
        # Reproducible even with prefetched examples, resumed epochs or a different worker count.
        state = random.getstate()
        try:
            random.seed(self.augmentation_seed + i)
            return self._item(i)
        finally:
            random.setstate(state)

    def _item(self, i):
        from ..models.loss import targets

        window = self.raw(i)
        if self.augment and random.random() < 0.12:
            window = window[random.randrange(1, 4) :]
        frames, meta = zip(*window)
        last = meta[-1]
        objects = [Label(**o) for o in last["objects"]]
        ui = dict(last["ui"])
        if self.augment and random.random() < 0.25:
            frames, objects = jitter(frames, objects, self.profile)
        flip = self.augment and random.random() < 0.5
        if flip:
            objects = [reflect(o, self.profile.width) for o in objects]
            if ui.get("drop_x") is not None:
                ui["drop_x"] = 1 - ui["drop_x"]
        x = inputs(
            frames,
            [m["timestamp"] for m in meta],
            self.geometry,
            flip,
            random.uniform(0.87, 1.12) if self.augment else 1.0,
        )
        y = targets(objects, ui, self.geometry)
        if len(frames) == 1:
            y["velocity_mask"].zero_()
            y["omega_mask"].zero_()
        return x, y
