"""Enriched high-stage panel from actual Mac histories, kept out of general estimates."""

import json
import time

from perception.data.schemas import digest, write_json
from planning.parallel import bounded, workers

from .futures import LEGACY, STREAMS, legacy, restore, rollout


def evaluate_root(task):
    row, policy, path, folder, contract = task
    output = folder / f"root-{row['index']:04}.json"
    if output.is_file():
        data = json.loads(output.read_bytes())
        if data["contract"] != contract or data["root"] != row["state_hash"]:
            raise ValueError("high-stage cache mismatch")
        return data
    actor = legacy(path) if policy == "ppo" else None
    t = time.perf_counter()
    env, p, ob = restore(row)
    snap = env.snapshot("exact")
    samples = []
    for stream in range(STREAMS):
        if (folder / "stop").exists() or (folder / "drain").exists():
            return None
        if stream:
            env.restore(snap)
        samples.append(
            rollout(
                row | {"index": 1000000 + row["index"]},
                policy,
                stream,
                env,
                p,
                ob,
                actor,
            )
        )
    data = dict(
        index=row["index"],
        contract=contract,
        root=row["state_hash"],
        samples=samples,
        seconds=time.perf_counter() - t,
    )
    write_json(output, data)
    return data


def run(c):
    opt = c.options["study"]["high"]
    source = c.input("dataset")
    path = c.input("checkpoint")
    if digest(source) != opt["sha256"] or digest(path) != LEGACY:
        raise ValueError("unexpected diagnostic inputs")
    roots = json.loads(source.read_bytes())[opt["start"] : opt["stop"]]
    if len(roots) != c.req.limits.max_episodes:
        raise ValueError("incomplete roots")
    tasks = [(row, opt["policy"], path, c.path, c.req.config_hash) for row in roots]
    data = []
    n = c.req.resources.cpu_workers

    def pulse(*_):
        c.progress("high-counterfactual", len(data), len(tasks), "roots")

    with workers(n, force=True) as pool:
        for item in bounded(
            pool, evaluate_root, tasks, n, stopping=c.stopping, pulse=pulse
        ):
            if item:
                data.append(item)
                c.checkpoint("high-counterfactual", dict(roots=len(data)))
                pulse()
    if len(data) != len(tasks):
        raise InterruptedError
    data.sort(key=lambda x: x["index"])
    write_json(c.path / "futures.json", data)
    c.output("future-panel", "futures.json")
    return dict(
        policy=opt["policy"],
        roots=len(data),
        streams=STREAMS,
        simulated_drops=sum(len(s["actions"]) for d in data for s in d["samples"]),
        top_pair_clears=sum(
            s["outcomes"][-1]["clears"] for d in data for s in d["samples"]
        ),
    )
