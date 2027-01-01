"""Compare deterministic policy actions and complete continuations on real boards.

No tuning and no lookahead. The prefix is restored on the collecting build.
Every policy receives the same publicly visible root and eight common futures.
Training replicates, source episodes and nested streams are not interchangeable.
Outputs stay separate from the static study and the locked start-of-game test.
"""

import argparse
import math
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from experiment_runtime.contracts import digest_obj
from experiment_runtime.studies import CLASSIC
from perception.data.schemas import digest, write_json
from planning.parallel import bounded, workers
from planning.spatial import futures
from planning.spatial.batch import extract
from planning.spatial.compare_next import matches
from planning.spatial.config import NAMES
from planning.spatial.drop_ancestry import trace
from planning.spatial.futures import HORIZONS, STREAMS, restore, rollout

from .curves import read
from .evidence import JOB
from .protocol import read_protocol

POLICIES = ("s0", "a3", "b3", "c3", "d3", "a4", "b4", "c4", "d4")
METRICS = (
    "score",
    "survived",
    "high_gain",
    "clears",
    "drops",
    "ticks",
    "longest_chain",
    "own_chain",
    "own_gain",
    "other_gain",
    "chains",
    "births",
    "margin",
    *NAMES,
)


def make_spec(folder, jobs, parents):
    from planning.policy import load_actor

    from .checkpoint_fork import model_hash
    from .curves import load_segment
    from .freeze import CORE
    from .parent_actor import registered

    protocol = read_protocol()
    if len(set(jobs)) != len(jobs) or any(not JOB.fullmatch(j) for j in jobs):
        raise ValueError("training job identifiers required")
    result = {}
    parents_by_seed = protocol["parent_by_train_seed"]
    for job in jobs:
        directory = folder / "campaign" / job
        key = load_segment(directory)
        meta = key["meta"]
        seed = meta["train_seed"]
        design = meta["design"]
        label = design["arm"] + str(design["stage"])
        source = directory / "actor.weights.pt"
        if (
            str(seed) not in parents_by_seed
            or design["arm"] not in CORE
            or label not in POLICIES
            or meta["strategy"]["feature_mode"] != "none"
            or meta["lookahead"]
            or meta["env"]["fixed_hold_ticks"] != 16
            or meta["env"]["drop_positions"] != 512
            or read(directory / "export.json")["version"] != design["end_epoch"]
            or digest(source) != meta["actor_sha256"]
        ):
            raise ValueError("unverified final update")
        spec = dict(
            path=source.relative_to(folder).as_posix(),
            sha=meta["actor_sha256"],
            job=job,
        )
        if (label, seed) in result:
            raise ValueError("duplicate policy")
        result[label, seed] = spec
    for s in parents:
        if s not in parents_by_seed.values():
            raise ValueError("unknown parent")
        seed = next(int(t) for t, k in parents_by_seed.items() if s == k)
        pin, expected = registered(s, folder / "campaign")
        source = folder / "inputs" / f"s0-{s}.weights.pt"
        sha = digest(source)
        if model_hash(load_actor(source, sha)) != expected or ("s0", seed) in result:
            raise ValueError("bad S0 parent")
        result["s0", seed] = dict(
            path=source.relative_to(folder).as_posix(), sha=sha, job=pin["job"]
        )
    return result


def contract(folder):
    source = read(folder / "source-manifest.json")
    src = folder / "snapshots.json"
    if (
        digest(src) != source["snapshots"]
        or source["hold_ticks"] != 16
        or source["streams"] != STREAMS
        or tuple(source["horizons"]) != HORIZONS
        or source["profile"] != digest(CLASSIC)
        or source["source_code"] != digest(Path(futures.__file__))
    ):
        raise ValueError("incompatible snapshot bank")
    bank = read(src)
    partitions = {}
    for i, row in enumerate(bank):
        s = row["episode_seed"]
        if (
            row["split"] not in {"train", "val", "test"}
            or i != row["index"]
            or partitions.setdefault(s, row["split"]) != row["split"]
        ):
            raise ValueError("split drift")
    if len(partitions) != source["episodes"]:
        raise ValueError("unexpected number of parent episodes")
    return bank, digest_obj([source, digest(Path(__file__)), "val+train"])


def label(arm, seed):
    if arm not in POLICIES or seed not in set(
        map(int, read_protocol()["parent_by_train_seed"])
    ):
        raise ValueError("unknown policy")
    return f"{arm}-{seed}"


@lru_cache(maxsize=20)
def actor(folder, path, sha):
    import torch

    from planning.policy import load_actor

    torch.set_num_threads(1)
    return load_actor(folder / path, sha)


def first(policy, ob):
    import torch

    from planning.policy import distribution, pack, tensor_inputs

    batch = {k: np.expand_dims(v, 0) for k, v in ob.items()}
    with torch.inference_mode():
        inputs = tensor_inputs(pack(batch, observable=True), "cpu")
        prob, _, ent = distribution(policy(inputs), inputs["action_mask"])
        count = int(inputs["action_mask"].sum())
        a = int(prob[0].argmax())
        if not 0 <= a < 512 or not ob["action_mask"][a]:
            raise ValueError("illegal proposal")
        return dict(
            action=a,
            entropy=float(ent[0]) / math.log(count) if count > 1 else 0.0,
            edge=int(min(a, 511 - a) < 0.15 * 512),
            center=int(0.35 * 512 <= a + 0.5 <= 0.65 * 512),
            left=int(a < 256),
            probability=float(prob[0, a]),
        )


class Observed:
    """Observe completed drop events after the action. The actor receives only its own input."""

    def __init__(self, world, p, current):
        self.world, self.p, self.kind = world, p, current
        frame = world.frame_state()
        self.before, self.danger = frame["objects"], frame["danger_line"]
        self.calls = self.own_gain = self.own_chain = self.chains = self.births = 0
        self.samples = {}
        self.first_top = None

    @property
    def score(self):
        return self.world.score

    def reseed_future(self, seed):
        if self.calls:
            raise ValueError("only reseed at the root")
        self.world.reseed_future(seed)

    def frame_state(self):
        return self.world.frame_state()

    def step_classic_interval(self, **args):
        ob, reward, end, cut, info = self.world.step_classic_interval(**args)
        after = self.world.frame_state()["objects"]
        self.calls += 1
        merges = info["merge_events"]
        partners, own = trace(self.before, after, self.kind, merges)
        self.own_gain += own
        self.own_chain = max(self.own_chain, len(partners))
        self.chains += int(len(partners) >= 2)
        fresh = [e for e in merges if e["result_type"] == 10]
        self.births += len(fresh)
        if fresh and self.first_top is None:
            child = next((q for q in after if q["id"] == fresh[0]["result_id"]), None)
            self.first_top = dict(
                drop=self.calls,
                x=None if child is None else child["x"] / self.p.width,
                y=None if child is None else child["y"] / self.p.height,
            )
        if self.calls in HORIZONS or end or cut:
            h = extract(ob, self.p, self.danger, native=True)[0]
            margin = self.danger - max(
                (q["y"] + self.p.radii[q["type"]] for q in after), default=0
            )
            self.samples[self.calls] = dict(
                own_chain=self.own_chain,
                own_gain=self.own_gain,
                chains=self.chains,
                births=self.births,
                margin=margin,
                **dict(zip(NAMES, map(float, h), strict=True)),
            )
        self.kind = int(ob["global"][: self.p.S].argmax())
        self.before = after
        return ob, reward, end, cut, info


def measure(board, policy):
    world, p, ob = restore(board)
    snap = world.snapshot("exact")
    initial = first(policy, ob)
    samples = []
    for stream in range(STREAMS):
        if stream:
            world.restore(snap)
        if world.state_hash() != board["state_hash"]:
            raise ValueError("drifting root")
        audit = Observed(world, p, board["current"])
        item = rollout(board, "ppo", stream, audit, p, ob, policy)
        if (
            item["actions"][0] != initial["action"]
            or len(item["actions"]) != audit.calls
        ):
            raise ValueError("changed actor or hidden preview")
        for q in item["outcomes"]:
            q.update(audit.samples[q["drops"]])
            q["other_gain"] = q["score"] - q["own_gain"]
            if q["other_gain"] < 0 or q["censored"]:
                raise ValueError("invalid credit or administrative limit")
        item["first_top"] = audit.first_top
        samples.append(item)
    return dict(root=initial, samples=samples)


def verify(board, outputs):
    if not outputs or board["split"] not in ("val", "train"):
        raise ValueError("development boards only")
    for result in outputs:
        samples = result["samples"]
        if [item["stream"] for item in samples] != list(range(STREAMS)):
            raise ValueError("not all streams")
        for s in samples:
            if (
                not 1 <= len(s["actions"]) <= max(HORIZONS)
                or s["actions"][0] != result["root"]["action"]
                or any(not 0 <= a < 512 for a in s["actions"])
                or len(s["tokens"]) != len(s["actions"])
                or s["tokens"][:2]
                != [board["current"], board["next"]][: len(s["tokens"])]
                or [q["horizon"] for q in s["outcomes"]] != list(HORIZONS)
                or any(
                    q["drops"] != min(q["horizon"], len(s["tokens"]))
                    or q["censored"]
                    or q["own_gain"] + q["other_gain"] != q["score"]
                    or min(q["own_gain"], q["other_gain"]) < 0
                    or any(not math.isfinite(q[k]) for k in METRICS)
                    for q in s["outcomes"]
                )
            ):
                raise ValueError("unmatched public decision or incomplete observation")
    for j in range(STREAMS):
        matches([result["samples"][j]["tokens"] for result in outputs])


def result_path(folder, name, index):
    return folder / "policy-bank" / name / f"{index:04d}.json"


def one_board(task):
    folder, board, signature, policies = task
    if board["split"] not in ("val", "train"):
        raise ValueError("development boards only")
    all_rows = []
    for name, spec in policies.items():
        dst = result_path(folder, name, board["index"])
        receipt = digest_obj(
            [signature, name, spec, board["state_hash"], board["index"]]
        )
        if not dst.exists():
            item = measure(board, actor(folder, spec["path"], spec["sha"]))
            verify(board, [item])
            block = dict(**item, signature=receipt)
            write_json(dst, dict(**block, sha=digest_obj(block)))
        row = read(dst)
        if row.pop("sha") != digest_obj(row) or row["signature"] != receipt:
            raise ValueError("stale or damaged result")
        all_rows.append(row)
    verify(board, all_rows)
    return board["index"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", nargs="*")
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    ap.add_argument("--parents", type=int, nargs="*", default=[])
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=200)
    ap.add_argument("--workers", type=int, default=1, choices=range(1, 9))
    args = ap.parse_args()
    folder = args.folder
    bank, signature = contract(folder)
    specs = make_spec(folder, args.jobs, args.parents)
    policies = {label(*key): spec for key, spec in specs.items()}
    if (
        not policies
        or args.start < 0
        or args.count <= 0
        or args.start + args.count > len(bank)
    ):
        raise ValueError("invalid policies or range")
    for name, spec in policies.items():
        prefix = folder / "policy-bank" / name
        prefix.mkdir(exist_ok=True, parents=True)
        pin = prefix / "manifest.json"
        desc = dict(policy=spec, signature=signature)
        if pin.exists() and read(pin) != desc:
            raise ValueError("policy or snapshot changed")
        if not pin.exists():
            write_json(pin, desc)
    tasks = [
        (folder, b, signature, policies)
        for b in bank[args.start : args.start + args.count]
        if b["split"] != "test"
    ]
    if not tasks:
        raise ValueError("empty split")
    start = time.monotonic()
    with workers(args.workers, force=True) as pool:
        for n, index in enumerate(bounded(pool, one_board, tasks, args.workers), 1):
            if n == 1 or n % 10 == 0 or n == len(tasks):
                print(n, len(tasks), index, round(time.monotonic() - start), flush=True)


if __name__ == "__main__":
    main()
