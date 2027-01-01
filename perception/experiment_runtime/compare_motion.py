"""Measurement on the exact intersection of observed bodies across temporal heads."""

import gzip
import json
import math
import random
from collections import defaultdict
from statistics import fmean

from perception.data.schemas import digest

from .paths import run_dir


def signed(key, v, gt):
    delta = v - gt
    if not math.isfinite(delta):
        raise ValueError("non-finite motion error")
    if key == "theta":
        return math.atan2(math.sin(delta), math.cos(delta))
    return delta


def interval(differences, seed, draws):
    if len(differences) < 2:
        return None
    rng = random.Random(seed)
    means = sorted(
        fmean(rng.choices(differences, k=len(differences))) for _ in range(draws)
    )
    return [means[round((draws - 1) * q)] for q in (0.025, 0.975)]


def measurements(streams, names, methods, *, seed, draws):
    if (
        not 2 <= len(names) <= 6
        or len(streams) != len(names)
        or len(methods) != len(names)
    ):
        raise ValueError("choose two to six heads")
    episodes = defaultdict(lambda: defaultdict(list))
    support = defaultdict(int)
    seen = set()
    for frames in zip(*streams, strict=True):
        values = [json.loads(x) for x in frames]
        first = values[0]
        episode = first["episode"]
        key = (episode, first["frame"], first["tick"])
        if key in seen or any(
            key != (v["episode"], v["frame"], v["tick"]) for v in values
        ):
            raise ValueError("observation schedule mismatch")
        seen.add(key)
        by_id = [{x["id"]: x for x in v["samples"]} for v in values]
        if any(
            len(row) != len(v["samples"]) or set(row) != set(by_id[0])
            for row, v in zip(by_id, values, strict=True)
        ):
            raise ValueError("GT identities changed")
        for entity, row in by_id[0].items():
            gt = row["gt"]
            if any(
                r[entity]["gt"] != gt or r[entity]["type"] != row["type"] for r in by_id
            ):
                raise ValueError("GT values changed")
            estimates = [
                r[entity]["estimates"].get(m, {})
                for r, m in zip(by_id, methods, strict=True)
            ]
            for k, y in gt.items():
                support[k] += 1
                if all(k in e for e in estimates):
                    errors = [abs(signed(k, e[k], y)) for e in estimates]
                    episodes[k][episode].append([*errors, abs(signed(k, 0.0, y))])
    if not episodes:
        raise ValueError("no common valid measurements")
    report = []
    for feature, group in sorted(episodes.items()):
        n = sum(map(len, group.values()))
        samples = [e for values in group.values() for e in values]
        for i, label in enumerate([*names, "stationary"]):
            changes = [fmean(e[i] - e[0] for e in values) for values in group.values()]
            report.append(
                dict(
                    feature=feature,
                    run=label,
                    method=methods[i] if i < len(names) else "zero",
                    common=n,
                    valid=support[feature],
                    episodes=len(group),
                    mae=fmean(e[i] for e in samples),
                    rmse=math.sqrt(fmean(e[i] ** 2 for e in samples)),
                    episode_delta=fmean(changes),
                    ci95=interval(changes, seed, draws),
                    limited=len(group) < 10,
                )
            )
    return dict(windows=len(seen), reference=names[0], rows=report)


def compare(db, ids, methods):
    from contextlib import ExitStack

    if len(set(zip(ids, methods, strict=True))) != len(ids) or not 2 <= len(ids) <= 6:
        raise ValueError("choose distinct (run, method) pairs")
    group = None
    with ExitStack() as stack:
        streams = []
        for j in ids:
            if db.job(j)["state"] != "succeeded":
                raise ValueError("unfinished motion run")
            files = {db.artifact(a["id"])["path"]: a["hash"] for a in db.artifacts(j)}
            root = run_dir(j, db.root)
            for name in ("manifest.json", "motion-samples.jsonl.gz"):
                if digest(root / name) != files.get(name):
                    raise ValueError("unsealed motion result")
            meta = json.loads((root / "manifest.json").read_bytes())
            s = meta["resolved"]
            e = s["experiment"]
            signature = (
                meta["inputs"]["dataset"]["hash"],
                e["split"],
                meta["environment_sha256"],
                s["seeds"]["audit"],
                s["selection"]["bootstrap"],
            )
            if e["kind"] != "motion" or group is not None and group != signature:
                raise ValueError("incompatible motion studies")
            group = signature
            streams.append(
                stack.enter_context(gzip.open(root / "motion-samples.jsonl.gz", "rt"))
            )
        out = measurements(streams, ids, methods, seed=group[3], draws=group[4])
        return out | dict(dataset=group[0], split=group[1])
