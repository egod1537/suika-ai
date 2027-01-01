"""One policy-only pass per locked model. Resume from sealed, whole games only."""

import gzip
import json
import os
import shutil
import time

import numpy as np
import torch

from experiment_runtime.contracts import digest_obj, encode, utc
from experiment_runtime.paths import ROOT, confined
from experiment_runtime.studies import CLASSIC
from perception.data.schemas import digest, write_json
from planning.policy import load_actor
from planning.spatial.episode import play
from planning.spatial.stages import from_episode, summarize
from planning.study_policy import policy_for
from planning.train_utils import initialize

from .protocol import panel, read_protocol
from .statistics import describe, survival
from .tables import parquet


def claim(root, name, sha, game_seeds, job, *, resume):
    """A new job ID cannot silently inspect a test panel for the same model a second time."""
    if name != "test":
        return
    folder = confined(root, "strategy-test-receipts")
    folder.mkdir(mode=0o700, exist_ok=True)
    path = confined(folder, digest_obj([sha, game_seeds]) + ".json")
    value = dict(job=job, sha256=sha, seeds=game_seeds)
    try:
        with path.open("x", encoding="utf8") as stream:
            stream.write(encode(value))
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError:
        if not resume or json.loads(path.read_bytes()) != value:
            raise ValueError("locked test already claimed") from None


def inputs(c, ev):
    src = c.input("checkpoint")
    pin = ev["pin"]
    if ev["panel"] in ("confirmation", "test") and (not pin or not ev["freeze"]):
        raise ValueError("unfrozen evaluation")
    sha = digest(src)
    if pin and (
        pin["job"] != src.parent.name
        or pin["actor"] != c.req.checkpoint_id
        or sha != pin["sha256"]
    ):
        raise ValueError("model not in frozen panel")
    if ev["source"] and (
        c.req.dataset_id != ev["source"]["id"]
        or digest(c.input("dataset")) != ev["source"]["sha256"]
    ):
        raise ValueError("changed screen/noise calibration")
    meta = json.loads(confined(src.parent, "run_manifest.json").read_bytes())
    manifest = json.loads(confined(src.parent, "manifest.json").read_bytes())
    s = manifest["resolved"]
    if (
        meta["stop_reason"] != "completed"
        or meta["config_hash"] != manifest["config_hash"]
        or meta["env_profile"] != digest(CLASSIC)
        or s["design"]["protocol"] != ev["protocol"]
        or meta["design"] != s["design"]
        or meta["strategy"] != s["spatial"]
        or meta["latest_epoch"] != s["design"]["end_epoch"]
        or ev["protocol"] != read_protocol()
        or meta["job_id"] != src.parent.name
        or digest(confined(src.parent, "checkpoint_index.json"))
        != meta["checkpoint_index_hash"]
    ):
        raise ValueError("incompatible training evidence")
    parent_reference = bool(
        pin
        and pin.get("epoch") == 0
        and pin["arm"] == "a"
        and s["design"]["initialization"] == "actor"
    )
    if (
        ev["panel"] == "stage"
        and not parent_reference
        and ev["replicate"] + 1 != s["design"]["stage"]
    ):
        raise ValueError("wrong gate")
    if ev["panel"] == "confirmation" or pin and "epoch" in pin:
        from perception.training.checkpoint import load_run
        from planning.policy import Actor

        from .checkpoint_fork import model_hash

        if not ev["freeze"] or ev["panel"] != "confirmation" and not parent_reference:
            raise ValueError("unapproved milestone")

        index = json.loads(src.read_bytes())
        [record] = [
            r for r in index["checkpoints"] if r["epoch"] == pin["epoch"] and r["valid"]
        ]
        state = confined(
            src.parent, f"checkpoints/step_{record['added_decisions']:09d}/state.pt"
        )
        if (
            record["sha256"] != pin["state_sha256"]
            or digest(state) != pin["state_sha256"]
        ):
            raise ValueError("changed milestone")
        checkpoint = load_run(state)
        actor = Actor(policy_for(s))
        actor.load_state_dict(
            {
                k: v
                for k, v in checkpoint["model"].items()
                if not k.startswith(("critic.", "auxiliary."))
            }
        )
        actor.eval()
        if (
            parent_reference
            and model_hash(actor) != meta["initialization"]["actor_hash"]
        ):
            raise ValueError("S0 actor changed")
        sha = record["sha256"]
    else:
        if sha != meta["actor_sha256"]:
            raise ValueError("different actor")
        actor = load_actor(src, sha)
        if actor.spec != policy_for(s):
            raise ValueError("actor schema")
    if pin and (pin["seed"] != meta["train_seed"] or pin["arm"] != s["design"]["arm"]):
        raise ValueError("treatment mismatch")
    return actor, sha, s, meta


def compressed(path, record):
    temp = path.with_suffix(".tmp")
    with gzip.open(temp, "wt", compresslevel=3, encoding="utf8") as f:
        json.dump(record, f, allow_nan=False, separators=(",", ":"))
    os.replace(temp, path)


def read_game(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        return json.load(f)


def session(c, actor, study, sha, seeds, run, mode="clean", sensor=None):
    folder = c.path / "replays" / mode
    folder.mkdir(exist_ok=True, parents=True)
    started = time.perf_counter()
    games = []
    stages = []
    last = 0.0
    for i, seed in enumerate(seeds):

        def pulse(step):
            nonlocal last
            if c.stopping():
                raise InterruptedError
            now = time.perf_counter()
            if now - last > 1.5:
                c.progress(
                    "public-policy",
                    i,
                    len(seeds),
                    "games",
                    mode=mode,
                    drops=step,
                    force=True,
                )
                last = now

        pulse(0)
        cache = folder / f"{i:03}.json.gz"
        if cache.exists():
            if not c.resume:
                raise ValueError("nonempty new evaluation")
            entry = read_game(cache)
            if (
                entry["identity"] != run
                or entry["game"]["seed"] != seed
                or entry["mode"] != mode
            ):
                raise ValueError("stale partial evaluation")
        else:
            deadline = c.started + c.req.limits.max_wall_seconds - 30
            if time.monotonic() >= deadline:
                raise InterruptedError("panel budget exhausted")
            entry = play(
                actor,
                study,
                seed,
                i,
                pulse=pulse,
                noise=sensor,
                debug=i == 0 and mode == "clean",
                deadline=deadline,
            )
            entry.update(
                identity=run,
                actor_sha256=sha,
                mode=mode,
                observation=study["model"]["observation"],
                schema="spatial-policy-replay-v1",
            )
            compressed(cache, entry)
            c.checkpoint("sealed-game", dict(episode=i, mode=mode, sha=digest(cache)))
        games.append(entry["game"])
        stages.append(from_episode(entry))
    return games, dict(
        summary=describe(games),
        stages=summarize(stages),
        survival=survival(games),
        survival_ticks=survival(games, "ticks"),
        seconds=time.perf_counter() - started,
        decision_count=sum(r["decisions"] for r in games),
    )


def seal_tables(c, manifest, games, mode="clean", *, full=True):
    folder = c.path / "replays" / mode
    header = dict(
        run_id=c.req.job_id,
        train_seed=manifest["train_seed"],
        arm=manifest["arm"],
        checkpoint=manifest["actor_sha256"],
        panel=manifest["panel"],
        mode=mode,
    )
    episodes = []
    transitions = []
    cycles = []
    refs = []
    for i, g in enumerate(games):
        path = folder / f"{i:03}.json.gz"
        entry = read_game(path)
        data = entry["game"]
        item = header | {
            k: v for k, v in data.items() if k not in ("raw_at", "sensor", "latency_ms")
        }
        item.update(
            episode_id=i,
            eval_seed=g["seed"],
            raw_score=g["score"],
            clear_events=g["number_removed"],
            highest_stage=g["max_tier"],
            termination_type=g["termination_reason"],
            compute_seconds=g["runtime_s"],
            terminal=g["termination_reason"] == "gameover",
            truncated=g["termination_reason"]
            in ("drop_limit", "decision_limit", "tick_limit"),
            error=g["termination_reason"]
            in ("error", "evaluation_budget", "observation_failure"),
            latency_p95_ms=float(np.quantile(g["latency_ms"], 0.95))
            if g["latency_ms"]
            else None,
        )
        item.update({"score_" + str(h): v for h, v in data["raw_at"].items()})
        episodes.append(item)
        if full:
            transitions.extend(header | row for row in entry["decisions"])
            cycles.extend(
                header | dict(episode_id=i, eval_seed=g["seed"]) | q
                for q in entry["cycles"]
            )
        refs.append(
            dict(
                episode=i,
                seed=g["seed"],
                file=path.relative_to(c.path).as_posix(),
                sha256=digest(path),
                initial_hash=g["initial_hash"],
                final_hash=g["final_hash"],
                drops=g["drops"],
                score=g["score"],
                tokens=entry["replay"]["tokens"],
            )
        )
    if full:
        if transitions:
            parquet(c.path / "decision_metrics.parquet", transitions)
            c.output("decision-metrics", "decision_metrics.parquet")
        parquet(c.path / "cycle_events.parquet", cycles)
        c.output("cycle-events", "cycle_events.parquet")
        parquet(c.path / "episode_metrics.parquet", episodes)
        shutil.copyfile(
            c.path / "episode_metrics.parquet", c.path / "eval_episode.parquet"
        )
        c.output("episode-metrics", "episode_metrics.parquet")
        c.output("eval-episode", "eval_episode.parquet")
    return episodes, refs


def run(c):
    initialize(c.req.seed, "cpu")
    ev = c.options["study"]["evaluation"]
    actor, sha, source, train = inputs(c, ev)
    name = ev["panel"]
    if name == "screen":
        from .sensor import screen_job

        return screen_job(c, actor, source)
    seeds = panel(ev["protocol"], name, replicate=ev["replicate"])
    if len(seeds) * (7 if name == "sensor" else 1) != c.req.limits.max_episodes or set(
        seeds
    ).intersection(train["fixed_panel"]):
        raise ValueError("evaluation split overlap")
    claim(ROOT, name, sha, seeds, c.req.job_id, resume=bool(c.resume))
    contract = dict(
        job=c.req.job_id,
        config_hash=c.req.config_hash,
        actor_sha256=sha,
        arm=source["design"]["arm"],
        train_seed=train["train_seed"],
        training_job=train["job_id"],
        git_commit=c.req.git_commit,
        dirty_flag=False,
        profile=digest(CLASSIC),
        strategy=source["spatial"],
        training=source["design"],
        env=source["env"],
        ppo=source["ppo"],
        panel=name,
        replicate=ev["replicate"],
        seeds=seeds,
        freeze=ev["freeze"],
        actor_rng=None,
        deterministic=True,
        lookahead=0,
        scheduler=dict(
            resources=c.req.resources.model_dump(), limits=c.req.limits.model_dump()
        ),
        remaining_at_admission=getattr(c, "strategy_budget", None),
    )
    run_id = digest_obj(
        {k: v for k, v in contract.items() if k != "remaining_at_admission"}
    )
    original = {k: v.detach().clone() for k, v in actor.state_dict().items()}
    c.checkpoint("panel-start", dict(identity=run_id))
    bundled = {}
    records = []
    replays = {}
    for mode in (
        ("clean", "measured", "coordinates", "missing", "class", "delay_1", "delay_2")
        if name == "sensor"
        else ("clean",)
    ):
        sensor = None
        if mode != "clean":
            from .sensor import Perturb

            sensor = Perturb(c.input("dataset"), actor.spec, mode)
        with torch.random.fork_rng(devices=[]):
            games, summary = session(c, actor, source, sha, seeds, run_id, mode, sensor)
        if sensor is not None:
            summary.update(
                unseen=sensor.unseen,
                counts={
                    k: sum(r["sensor"].get(k, 0) for r in games) for k in sensor.counts
                },
            )
        bundled[mode] = summary
        rows, refs = seal_tables(c, contract, games, mode, full=mode == "clean")
        records.extend(rows)
        replays[mode] = refs
        if mode == "clean":
            write_json(c.path / "scores.json", games)
            c.output("scores", "scores.json")
    if not all(torch.equal(actor.state_dict()[k], v) for k, v in original.items()):
        raise ValueError("actor changed during evaluation")
    if name == "sensor":
        parquet(c.path / "robustness.parquet", records)
        c.output("robustness", "robustness.parquet")
    write_json(
        c.path / "run_manifest.json",
        contract
        | dict(
            ended=utc(),
            identity=run_id,
            results=bundled,
            actor_unchanged=True,
            stop_reason="completed",
            episode_count=len(records),
        ),
    )
    write_json(c.path / "replay_index.json", replays)
    c.output("replay-index", "replay_index.json")
    c.output("run-manifest", "run_manifest.json")
    clean = bundled["clean"]["summary"]
    return dict(
        panel=name,
        checkpoint=c.req.checkpoint_id,
        training_job=train["job_id"],
        scored=len(seeds),
        search_calls=0,
        policy_p95_ms=(clean["latency_ms"] or {}).get("p95"),
        **clean,
    )
