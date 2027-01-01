"""Synchronous clipped PPO, true on-policy old probabilities and step discounts."""

import math
import time

import numpy as np
import torch

from perception.data.schemas import digest

from .evaluation import actor_copy, actor_scores
from .learning import loss
from .policy import ActorCritic, spec_from_dict, tensor_inputs
from .rollout import Worlds, collect, spec_for
from .state import seed_for
from .train_utils import Training, initialize


def initialize_wait(model, mass):
    """Set a prior on the initial wait bias. No logit adjustment at sampling or evaluation."""
    if mass == 0:
        return
    if not 0 < mass <= 0.25 or not getattr(model.spec, "wait_ticks", ()):
        raise ValueError("initial wait mass")
    waits = len(model.spec.wait_ticks)
    drops = model.spec.actions - waits
    bias = math.log((drops / waits) * mass / (1 - mass))
    torch.nn.init.constant_(model.wait.bias, bias)


def update(t, batch, version, pulse=lambda: None):
    if batch.version != version or (batch.raw["policy_version"] != version).any():
        raise ValueError("policy_version leak")
    x = tensor_inputs(batch.inputs, t.device)
    outputs = {k: v.to(t.device) for k, v in batch.samples.items()}
    queries = batch.queries.to(t.device) if batch.queries is not None else None
    if (queries is not None) != bool(t.cfg.get("cache_spatial")):
        raise ValueError("spatial cache mismatch")
    m = len(outputs["actions"])
    aux = None
    if "aux_target" in outputs:
        from .auxiliary import Auxiliary

        aux = Auxiliary(t.cfg["study"]["model"])
    rows = []
    count = 0
    stopped = False
    start = time.perf_counter()
    t.model.train()
    for _ in range(t.cfg["update_epochs"]):
        epoch = []
        for idx in torch.randperm(m).split(t.cfg["minibatch"]):
            pulse()
            ids = idx.to(t.device)
            mini = {k: a.index_select(0, ids) for k, a in x.items()}
            targets = {k: a.index_select(0, ids) for k, a in outputs.items()} | dict(
                action_mask=mini["action_mask"], version=batch.version
            )
            t.opt.zero_grad(set_to_none=True)
            if aux:
                logits, values, auxiliary = t.model(
                    mini,
                    queries=None if queries is None else queries.index_select(0, ids),
                    labels=True,
                )
            elif queries is None:
                logits, values = t.model(mini)
            else:
                logits, values = t.model(mini, queries=queries.index_select(0, ids))
            objective, stats = loss(
                logits,
                values,
                targets,
                version=version,
                clip=t.cfg["clip"],
                value_coef=t.cfg["value_coef"],
                entropy_coef=t.cfg["entropy_coef"],
            )
            if aux:
                objective = aux.total(t.model, objective, auxiliary, targets, not rows)
            if (
                not torch.isfinite(stats).all().item()
                or not torch.isfinite(objective).item()
            ):
                raise FloatingPointError("non-finite PPO loss")
            objective.backward()
            grad = torch.nn.utils.clip_grad_norm_(
                t.model.parameters(), t.cfg["grad_clip"], error_if_nonfinite=True
            )
            t.opt.step()
            t.schedule.step()
            t.step += 1
            value = stats.cpu().tolist() + [grad.item()]
            epoch.append(value)
            count += len(idx)
        rows.extend(epoch)
        if np.mean(epoch, axis=0)[4] > t.cfg["target_kl"]:
            stopped = True
            break
    duration = time.perf_counter() - start
    keys = (
        "loss",
        "actor_loss",
        "critic_loss",
        "entropy",
        "kl",
        "clip_fraction",
        "grad_norm",
    )
    return (
        dict(zip(keys, map(float, np.mean(rows, axis=0)), strict=True))
        | dict(
            early_kl=stopped,
            learner_s=duration,
            update_samples_s=count / duration,
            updates=len(rows),
            update_samples=count,
            lr=t.opt.param_groups[0]["lr"],
        )
        | (aux.metrics() if aux else {})
    )


def noise_fraction(version, rounds):
    return 0.8 * min(1.0, max(0.0, (version / rounds - 0.1) / 0.4))


def trained_with_noise(fraction, counters):
    return fraction >= 0.8 and counters.get("total_perturbed_objects", 0) > 0


def same_ppo_source(raw, seed, reward_scale):
    return (
        raw["identity"]["seed"] == seed
        and raw["identity"]["algorithm"] == "ppo"
        and raw["normalization"]["reward_scale"] == reward_scale
        and raw["normalization"].get("value_mean", 0.0) == 0.0
    )


def train(c):
    opts = c.options
    device = opts["device"]
    initialize(c.req.seed, device)
    cfg = dict(
        device=device,
        envs=opts.get("envs", 8),
        horizon=opts.get("horizon", 128),
        update_epochs=opts.get("updates", 4),
        minibatch=opts.get("minibatch", 128),
        gamma=opts.get("gamma", 0.995),
        gae_lambda=0.95,
        clip=0.2,
        reward_scale=opts.get("reward_scale", 32.0),
        value_coef=0.5,
        entropy_coef=opts.get("entropy", 0.01),
        lr=opts.get("lr", 0.0003),
        grad_clip=0.5,
        target_kl=0.02,
        observable=True,
        time_limit_bootstrap=True,
    )
    if opts.get("cache_spatial"):
        cfg["cache_spatial"] = True
    study = opts.get("study")
    if study:
        from .study_policy import policy_for

        cfg.update(
            study=study,
            **{
                k: study["ppo"][k]
                for k in ("gae_lambda", "clip", "value_coef", "grad_clip", "target_kl")
            },
        )
        spec = policy_for(study)
    else:
        spec = spec_for(opts.get("head", "flat"))
    batch = cfg["envs"] * cfg["horizon"]
    rounds = c.req.limits.max_steps
    design = study.get("design") if study else None
    if design:
        rounds += design["begin_epoch"]
        if (
            rounds != design["end_epoch"]
            or batch != design["protocol"]["decision_batch"]
        ):
            raise ValueError("sealed PPO budget mismatch")
    target = study["experiment"]["budget"] if study else rounds * batch
    teacher = c.req.checkpoint_id
    perturb = None
    finetune = bool(study and study["experiment"].get("initialization") == "ppo")
    if finetune and not teacher:
        raise ValueError("PPO initialization is required")
    if study and study["model"]["curriculum"] in ("C1", "C2"):
        cfg["start_manifest"] = digest(c.input("dataset"))
    if teacher:
        cfg["initial_model"] = digest(c.input("checkpoint"))
    if opts.get("measured"):
        from .noise import MeasuredNoise

        path = c.input("dataset")
        cfg["noise_profile"] = digest(path)
        cfg["mixture"] = "clean-10%,ramp-40%,measured-80/clean-20"
        cfg["select_after_ramp"] = True
        perturb = MeasuredNoise(path, spec)
    algorithm = (
        "ppo-noise"
        if perturb
        else "ppo-clean"
        if finetune
        else "ppo-teacher"
        if teacher and not design
        else "ppo"
    )
    t = Training(
        c,
        cfg,
        spec,
        algorithm,
        data_hash=cfg.get("noise_profile", cfg.get("initial_model")),
    )
    if teacher and not design:
        raw = torch.load(c.input("checkpoint"), map_location="cpu", weights_only=True)
        if raw["format"] != "policy-value-v1" or spec_from_dict(raw["spec"]) != spec:
            raise ValueError("teacher identity")
        if (
            study
            and study["model"]["imitation"]
            and (
                raw["identity"]["algorithm"] != "imitation"
                or raw["identity"]["seed"] != c.req.seed
            )
        ):
            raise ValueError("require the matched supervised initialization")
        if study and study["model"]["imitation"]:
            source = raw["identity"]
            if not source.get("teacher_samples") or (
                source.get("teacher_config") != "teacher"
                and study["experiment"]["stage"] != "smoke"
            ):
                raise ValueError("incomplete teacher collection")
        t.model.load_state_dict(raw["model"])
        # A teacher's standardized value is in other units. Keep its actor and
        # shared encoder. Initialize the critic and optimizer afresh.
        if finetune:
            if not same_ppo_source(raw, c.req.seed, cfg["reward_scale"]):
                raise ValueError("require the matched PPO seed and score normalization")
        elif not perturb:
            t.model.critic.reset_parameters()
        elif (
            not raw["identity"]["algorithm"].startswith("ppo")
            or raw["normalization"]["reward_scale"] != cfg["reward_scale"]
        ):
            raise ValueError(
                "robustness fine-tuning requires a PPO model in compatible units"
            )
    if study and not teacher and not c.resume:
        initialize_wait(t.model, study["ppo"].get("initial_wait_mass", 0))
    schedule_target = design["schedule_decisions"] if design else target
    t.optimizer(cfg["update_epochs"] * math.ceil(schedule_target / cfg["minibatch"]))
    old = ActorCritic(spec)
    t.resume()
    ledger = None
    tick_origin = 0
    if design:
        from .long_horizon.checkpoint_fork import start
        from .long_horizon.ledger import Ledger

        fork = start(t, study)
        tick_origin = fork["start_ticks"]
        if not c.resume and design["initialization"] != "resume":
            initialize(c.req.seed, device)
    worlds = Worlds(
        cfg["envs"],
        c.req.resources.cpu_workers,
        c.req.seed,
        t.extra.get("worlds"),
        spec=spec,
        study=study,
        starts=c.input("dataset")
        if study and study["model"]["curriculum"] in ("C1", "C2")
        else None,
    )
    counters = t.extra.get(
        "counters",
        dict(
            decisions=0,
            total_episodes=0,
            total_completed_score=0,
            training_peak=None,
            top_tier_games=0 if spec.x_bounds else None,
            total_ticks=0,
            errors=0,
            raw_reward=0.0,
            total_updates=0,
        ),
    )
    version_ends = t.extra.get("version_ends", [])
    selected = t.extra.get("selected")
    if study:
        counters.setdefault("total_removals", 0)
        counters.setdefault("total_waits", 0)
        counters.setdefault("total_drops", 0)
        from .study_training import StudyLog

        log = StudyLog(c, t, study)
        if design:
            ledger = Ledger(c, t, study, fork)
    starting = next(t.model.parameters()).detach().cpu().clone()

    def save(best=False, metrics=None, validation=False):
        extra = dict(worlds=worlds.state(), counters=counters)
        if study:
            extra.update(
                version_ends=version_ends,
                selected=selected,
                journal=log.journal.marker(),
            )
        if ledger:
            extra.update(fork=fork, metrics=result)
        t.save(extra, best=best)
        if ledger:
            ledger.archive(
                metrics or counters | dict(wall_seconds=t.elapsed()), validation
            )

    result = t.extra.get("metrics", {})
    if not c.resume:
        initial = bool(ledger and t.epoch == 0 and 0 in design["checkpoints"])
        if initial:
            from .study_eval import validation

            def baseline_pulse(i, n):
                if c.stopping():
                    raise InterruptedError
                t.beat("initial_validation", 0, target)

            with torch.random.fork_rng(devices=[]):
                _, result = validation(c, study, actor_copy(t.model), 0, baseline_pulse)
        save(validation=initial)
    while t.epoch < rounds and counters["decisions"] < target:
        if (
            study
            and counters["total_ticks"] - tick_origin >= study["env"]["train_ticks"]
        ):
            raise InterruptedError("training tick budget")
        if c.stopping():
            raise InterruptedError
        # Immutable CPU actor. No optimizer update until this rollout is fully closed.
        old.load_state_dict(t.model.state_dict())
        old.requires_grad_(False)
        before = time.perf_counter()
        version = t.epoch

        def collecting(phase, i, n):
            if c.stopping():
                raise InterruptedError
            t.beat(phase, counters["decisions"] + i * worlds.count, target)

        fraction = 0.0
        if perturb:
            fraction = noise_fraction(version, rounds)
            perturb.reset(seed_for("noise-train", c.req.seed, version), fraction)
        batch_data = collect(
            worlds,
            old,
            min(cfg["horizon"], (target - counters["decisions"]) // worlds.count),
            version,
            cfg,
            progress=collecting,
            perturb=perturb,
        )

        batch = batch_data.raw["actions"].size

        def pulse():
            if c.stopping():
                raise InterruptedError
            t.beat("learn", counters["decisions"] + batch, target)

        learned = update(t, batch_data, version, pulse)
        data = batch_data.metrics
        steps = time.perf_counter() - before
        if perturb:
            for name in perturb.counts:
                key = "total_" + name
                counters[key] = counters.get(key, 0) + data[name]
        counters["decisions"] += batch
        counters["total_ticks"] += data["physics_ticks"]
        counters["errors"] += data["invalid"]
        counters["total_episodes"] += data["episodes"]
        counters["total_completed_score"] += data["score_sum"]
        if data["score_peak"] is not None:
            counters["training_peak"] = max(
                counters["training_peak"] or 0, data["score_peak"]
            )
        if data["top_games"] is not None:
            counters["top_tier_games"] += data["top_games"]
        counters["raw_reward"] += float(
            batch_data.raw.get("base_reward", batch_data.raw["reward"])[
                batch_data.raw["valid"]
            ].sum()
        )
        if "spatial_s" in data:
            counters["training_reward"] = counters.get("training_reward", 0.0) + float(
                batch_data.raw["reward"][batch_data.raw["valid"]].sum()
                / cfg["reward_scale"]
            )
            learned["entropy_normalized"] = learned["entropy"] / max(
                data["legal_entropy_max"], 1e-9
            )
        counters["total_updates"] += learned["updates"]
        if study:
            counters["total_removals"] += data["cycle_events"]
            counters["total_waits"] += data["waits"]
            counters["total_drops"] += data["drops"]
            version_ends.append(worlds.games.turn)
            log.record(worlds, batch_data, version)
        del batch_data
        t.epoch += 1
        validate = t.epoch in (1, rounds) or t.epoch % max(10, rounds // 5) == 0
        if design:
            validate = t.epoch in design["checkpoints"]
            rules = design["protocol"]["gates"]
            counters["kl_streak"] = (
                counters.get("kl_streak", 0) + 1
                if learned["kl"] > rules["unstable_kl"]
                else 0
            )
            if counters["kl_streak"] >= rules["unstable_epochs"]:
                raise FloatingPointError(
                    "consecutive high KL, keep last safe checkpoint"
                )
        elif study:
            validate = log.due(counters["decisions"], batch, target, t.epoch)
        best = False
        # Earlier clean and ramp checkpoints remain in the training log.
        # Only a policy that experienced the full mixture can win a noise run.
        eligible = not perturb or trained_with_noise(fraction, counters)
        if finetune:
            # Give both the clean and perturbed arms the same selection window.
            eligible = eligible and 2 * version >= rounds
        val_score = None
        if validate:

            def pulse_eval(i, n):
                if c.stopping():
                    raise InterruptedError
                t.beat("validation", counters["decisions"], target)

            if study:
                from .study_eval import validation

                with torch.random.fork_rng(devices=[]):
                    _, result = validation(
                        c, study, actor_copy(t.model), t.epoch, pulse_eval
                    )
                val_score = result["median_score"]
                data.update(
                    val_mean=result["mean_score"],
                    val_drops=result["mean_drops"],
                    val_p95_ms=result["p95_ms"],
                    val_success_rate=result["success_rate"],
                    val_double_removals=result["double_removals"],
                    val_ticks=result["mean_ticks"],
                )
            else:
                _, result = actor_scores(
                    actor_copy(t.model),
                    opts.get("val_games", 8),
                    pulse=pulse_eval,
                    suite="classic-train-monitor" if spec.x_bounds else "validation",
                )
                val_score = result.get("score_mean")
            if (
                eligible
                and val_score is not None
                and result["illegal"] == 0
                and not result["errors"]
                and result["decision_p95_ms"]
                < (study["selection"]["latency_ms"] if study else 40)
                and val_score > t.best
            ):
                if study:
                    selected = result
                t.best = val_score
                best = True
        throughput = batch / steps
        m = (
            data
            | learned
            | counters
            | dict(
                epoch=t.epoch,
                step=t.step,
                policy_version=version,
                noise_fraction=fraction,
                eligible_for_export=eligible,
                samples_s=throughput,
                seconds_per_100k=100000 / throughput,
                val_score=val_score,
                wall_seconds=t.elapsed(),
                device=device,
                algorithm=t.algorithm,
            )
        )
        t.log(m)
        t.beat(
            "ppo_train",
            counters["decisions"],
            target,
            force=True,
            samples_s=throughput,
            score_mean=m["score_mean"],
            loss=m["loss"],
            eta=(target - counters["decisions"]) / throughput,
            kl=m["kl"],
            entropy=m["entropy"],
        )
        save(best, m, validate)
        if c.stopping() and t.epoch < rounds:
            raise InterruptedError
    if study and counters["decisions"] != target:
        raise ValueError("study did not seal its full decision budget")
    delta = float((next(t.model.parameters()).detach().cpu() - starting).abs().max())
    if not c.resume and not delta > 0:
        raise FloatingPointError("unchanged PPO parameters")
    if perturb and not trained_with_noise(noise_fraction(rounds - 1, rounds), counters):
        raise ValueError("no full-mixture PPO update")
    if worlds.web:
        worlds.games.export(
            c, t.identity, cfg["horizon"], counters, version_ends=version_ends
        )
    if worlds.curriculum:
        worlds.curriculum.export(c)
    if ledger:
        if (
            result["epoch"] != t.epoch
            or result["decision_p95_ms"] >= study["selection"]["latency_ms"]
        ):
            raise ValueError("ineligible final checkpoint")
        selected = result
    if study:
        log.finish(worlds, selected)
    sha = t.export(use_best=not ledger and math.isfinite(t.best))
    if ledger:
        ledger.finish(counters, sha)
    return dict(
        **counters,
        **(
            dict(
                validation=selected,
                observation=study["model"]["observation"],
                promoted=False,
            )
            if study
            else {}
        ),
        algorithm=t.algorithm,
        device=device,
        epochs=t.epoch,
        step=t.step,
        seconds=t.elapsed(),
        gamma=cfg["gamma"],
        samples_s=counters["decisions"] / t.elapsed(),
        params=t.params,
        actor_sha256=sha,
        best_val=t.best if math.isfinite(t.best) else None,
        final_validation=result,
        training_average=(
            counters["total_completed_score"] / counters["total_episodes"]
            if counters["total_episodes"]
            else None
        ),
        max_weight_delta=delta,
        teacher=None if design else teacher,
        teacher_samples=raw["identity"].get("teacher_samples")
        if teacher and not design
        else None,
        optimizer_reset=fork["optimizer_reset"] if design else not bool(c.resume),
        resumed=bool(c.resume),
        critic_reset=fork["critic_reset"]
        if design
        else bool(teacher and not perturb and not c.resume),
        noise_profile=cfg.get("noise_profile"),
        unsupported_noise_types=perturb.unseen if perturb else [],
        action_bins=spec.actions,
        search_calls=0,
    )
