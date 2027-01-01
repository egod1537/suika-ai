"""One bounded CPU inference server per experiment, only for MCTS comparisons.

Each independent process owns a duplex pipe and can be waiting for at most one
request. Only public tensors leave the search worker. The spawned workers
never load torch, the learner checkpoint, or the Metal runtime.
"""

import hashlib
import math
import multiprocessing as mp
import threading
import time
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from multiprocessing.connection import wait

import numpy as np

from perception.data.schemas import digest

from .state import FEATURES, Profile, environment, validate_observation


class Frozen:
    def __init__(self, path):
        import torch

        from .policy import ActorCritic, PolicySpec
        from .rollout import spec_for

        torch.set_num_threads(1)
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
        self.version = digest(path)
        state = torch.load(path, weights_only=True, map_location="cpu")
        spec = PolicySpec(**state["spec"])
        if (
            state["format"] != "policy-value-v1"
            or state["identity"]["algorithm"] != "imitation"
            or spec != spec_for(spec.head)
        ):
            raise ValueError("expected supervised future-score model")
        self.model = ActorCritic(spec)
        self.model.load_state_dict(state["model"])
        self.model.requires_grad_(False).eval()
        self.mean = float(state["normalization"]["value_mean"])
        self.scale = float(state["normalization"]["reward_scale"])
        if not (math.isfinite(self.mean) and 0 < self.scale < math.inf):
            raise ValueError("critic units")

    def __call__(self, observations):
        import torch

        from .policy import distribution, pack, tensor_inputs

        with torch.inference_mode():
            public = {k: np.stack([r[k] for r in observations]) for k in FEATURES}
            x = tensor_inputs(pack(public, observable=True))
            if not np.array_equal(x["action_mask"].numpy(), public["action_mask"]):
                raise ValueError("hidden-mask teacher not supported")
            z, v = self.model(x)
            pi = distribution(z, x["action_mask"])[0].numpy()
            values = (v * self.scale + self.mean).numpy()
            if not np.isfinite(values).all():
                raise FloatingPointError("invalid leaf")
            return [
                (a.copy(), max(0.0, float(b))) for a, b in zip(pi, values, strict=True)
            ]


def observation_key(ob, version):
    h = hashlib.blake2b(digest_size=24, person=b"public-leaf-v1")
    h.update(version.encode("ascii"))
    for key in FEATURES:
        h.update(np.asarray(ob[key]).tobytes())
    return h.digest()


class Batcher:
    def __init__(self, predict, profile, identity, *, capacity=2048, wait_ms=1.0):
        if not (0 <= capacity <= 4096 and 0 <= wait_ms <= 5):
            raise ValueError("inference bounds")
        self.predict = predict
        self.profile = profile
        self.identity = identity
        self.cache = OrderedDict()
        self.capacity = capacity
        self.delay = wait_ms / 1000.0
        self.stopped = threading.Event()
        self.error = None
        self.stats = dict(
            requests=0,
            batches=0,
            computed=0,
            hits=0,
            peak_batch=0,
            queue_ms=0.0,
            forward_ms=0.0,
            expired=0,
        )

    def process(self, messages):
        self.stats["requests"] += len(messages)
        results = {}
        unknown = {}
        keys = []
        for identity, seq, submitted, deadline, ob in messages:
            if identity != self.identity or type(seq) != int:
                raise ValueError("foreign inference request")
            self.stats["queue_ms"] += (time.monotonic() - submitted) * 1000.0
            if time.monotonic() >= deadline:
                self.stats["expired"] += 1
                keys.append(None)
                continue
            validate_observation(ob, self.profile)
            key = observation_key(ob, self.identity[-1])
            keys.append(key)
            if key in self.cache:
                results[key] = self.cache[key]
                self.cache.move_to_end(key)
                self.stats["hits"] += 1
            elif key in unknown:
                self.stats["hits"] += 1
            else:
                unknown[key] = ob
        if unknown:
            t = time.perf_counter()
            for key, result in zip(
                unknown, self.predict(list(unknown.values())), strict=True
            ):
                results[key] = result
                self.cache[key] = result
                while len(self.cache) > self.capacity:
                    self.cache.popitem(last=False)
            self.stats["forward_ms"] += (time.perf_counter() - t) * 1000.0
            self.stats["computed"] += len(unknown)
            self.stats["batches"] += 1
            self.stats["peak_batch"] = max(self.stats["peak_batch"], len(unknown))
        return [
            (m[0], m[1], results.get(k)) for m, k in zip(messages, keys, strict=True)
        ]

    def serve(self, channels):
        try:
            while not self.stopped.is_set():
                ready = wait(channels, timeout=0.05)
                if not ready:
                    continue
                until = time.monotonic() + self.delay
                while len(ready) < len(channels) and time.monotonic() < until:
                    ready.extend(
                        wait(
                            [x for x in channels if x not in ready],
                            timeout=max(0.0, until - time.monotonic()),
                        )
                    )
                messages = [x.recv() for x in ready]
                output = self.process(messages)
                for client, answer in zip(ready, output, strict=True):
                    client.send(answer)
        except BaseException as exc:
            self.error = exc
        finally:
            for x in channels:
                x.close()


_client = None
_version = None
_seq = 0


def init_worker(pool, identity):
    global _client, _version
    _client = pool.get(timeout=15.0)
    _version = identity


def predict(ob, deadline=None):
    global _seq
    if _client is None:
        raise ValueError("missing CPU inference server")
    _seq += 1
    now = time.monotonic()
    until = min(now + 10.0, deadline) if deadline is not None else now + 10.0
    if now >= until:
        raise TimeoutError("leaf deadline")
    _client.send((_version, _seq, now, until, {k: ob[k] for k in FEATURES}))
    if not _client.poll(max(0.0, until - time.monotonic())):
        raise TimeoutError("leaf timed out")
    identity, seq, result = _client.recv()
    if identity != _version or seq != _seq:
        raise RuntimeError("stale leaf response")
    if result is None:
        raise TimeoutError("expired leaf")
    return result


@contextmanager
def neural_pool(c):
    n = c.req.resources.cpu_workers - 1  # reserve one CPU slot for batching
    if not 1 <= n <= 7:
        raise ValueError("inference process budget")
    p = Profile.of(environment())
    net = Frozen(c.input("checkpoint"))
    identity = (c.req.job_id, c.req.profile_id, net.version)
    server = Batcher(net, p, identity, wait_ms=c.options.get("wait_ms", 1.0))
    ctx = mp.get_context("spawn")
    pipes = [ctx.Pipe() for _ in range(n)]
    clients = ctx.Queue(maxsize=n)
    for _, child in pipes:
        clients.put(child)
    thread = threading.Thread(
        target=server.serve, args=([s for s, _ in pipes],), daemon=True
    )
    thread.start()
    try:
        with ProcessPoolExecutor(
            n, mp_context=ctx, initializer=init_worker, initargs=(clients, identity)
        ) as pool:
            yield pool, server.stats
    finally:
        server.stopped.set()
        thread.join(10.0)
        for _, child in pipes:
            child.close()
        clients.close()
        clients.join_thread()
        if server.error:
            raise server.error
        if thread.is_alive():
            raise TimeoutError("inference shutdown")
