"""Bounded episode scheduling and independent root trees."""

import multiprocessing as mp
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import replace

from .search import merge, search
from .state import Profile, environment, same


def bounded(
    pool, fn, tasks, limit, *, stopping=lambda: False, pulse=lambda *_: None, attempts=0
):
    if limit < 1 or not 0 <= attempts <= 2:
        raise ValueError("bad work limit")
    pending = {}
    tasks = iter(tasks)
    exhausted = False
    while True:
        while not exhausted and len(pending) < limit and not stopping():
            item = next(tasks, None)
            if item is None:
                exhausted = True
                break
            if pool is None:
                yield fn(item)
            else:
                pending[pool.submit(fn, item)] = (item, 0)
        if not pending:
            return
        pulse(len(pending))
        done, _ = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
        for future in done:
            task, n = pending.pop(future)
            try:
                value = future.result()
            except (OSError, TimeoutError):
                if n >= attempts:
                    raise
                pending[pool.submit(fn, task)] = (task, n + 1)
                continue
            yield value


@contextmanager
def workers(n, *, force=False):
    if n == 1 and not force:
        yield None
        return
    if n < 1 or n > 8:
        raise ValueError("worker count")
    with ProcessPoolExecutor(n, mp_context=mp.get_context("spawn")) as pool:
        yield pool


def split(n, w):
    if w < 1 or n < 1:
        raise ValueError("empty budget")
    q, r = divmod(n, w)
    return [(i * q + min(i, r), q + int(i < r)) for i in range(min(n, w))]


def _part(task):
    from merge_sim import Snapshot

    data, options, seed, offset, deadline, sent = task
    t = time.monotonic()
    env = environment()
    env.restore(Snapshot.from_bytes(data))
    p = Profile.of(env)
    t2 = time.monotonic()
    result = search(env, p, options, seed, offset=offset, deadline=deadline)
    result.update(ipc_ms=(t - sent) * 1000, replay_ms=(t2 - t) * 1000, offset=offset)
    return result


def root_search(env, p, opt, seed, pool, n, *, seconds=None):
    start = time.monotonic()
    deadline = start + seconds if seconds else None
    before = env.state_hash()
    public = env.observe()
    data = env.snapshot("exact").to_bytes()
    encoded = time.monotonic()
    if n == 1 and pool is None:
        rows = [search(env, p, opt, seed, deadline=deadline)]
    else:
        jobs = [
            (
                data,
                replace(
                    opt,
                    simulations=count,
                    tick_limit=ticks,
                    bytes_limit=opt.bytes_limit // n,
                    node_limit=max(1, opt.node_limit // n),
                ),
                seed,
                offset,
                deadline,
                time.monotonic(),
            )
            for (offset, count), (_, ticks) in zip(
                split(opt.simulations, n), split(opt.tick_limit, n)
            )
        ]
        rows = sorted(bounded(pool, _part, jobs, n), key=lambda x: x["offset"])
    merged = merge(rows)
    if before != env.state_hash() or not same(public, env.observe()):
        raise AssertionError("root changed")
    if (
        sum(merged["visits"]) != merged["completed"]
        or merged["completed"] > opt.simulations
    ):
        raise AssertionError("budget mismatch")
    return merged | dict(
        serialization_ms=(encoded - start) * 1000,
        ipc_ms=max(r.get("ipc_ms", 0) for r in rows),
        replay_ms=max(r.get("replay_ms", 0) for r in rows),
        wire_bytes=len(data),
        latency_ms=(time.monotonic() - start) * 1000,
        redundant_first_visits=sum(sum(int(v > 0) for v in r["visits"]) for r in rows)
        - sum(int(v > 0) for v in merged["visits"]),
    )
