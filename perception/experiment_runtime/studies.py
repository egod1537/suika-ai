"""Config-driven experiment profiles for the existing single-writer runtime."""

import copy
import json
import platform
import sys
from importlib.metadata import version

from perception.data.schemas import digest, write_json

from .contracts import digest_obj, safe_id
from .paths import PROJECT, ROOT

FOLDER = PROJECT / "configs" / "experiments"
CLASSIC = FOLDER / "classic.json"
MATRIX = FOLDER / "next.json"


def matrix():
    return json.loads(MATRIX.read_bytes())


def resolve(m, name, stage):
    safe_id(name)
    data = copy.deepcopy(
        {
            k: m[k]
            for k in (
                "schema",
                "seeds",
                "env",
                "model",
                "ppo",
                "reward",
                "resources",
                "search",
                "selection",
            )
        }
    )
    if stage == "benchmark":
        spec = m["measurements"][name]
        changes = spec.get("changes", {})
        if spec["kind"] == "motion":
            data["motion"] = copy.deepcopy(m["motion"])
        data["experiment"] = dict(
            id=name,
            stage=stage,
            split=spec.get("split", "val"),
            **{k: v for k, v in spec.items() if k not in ("changes", "split")},
        )
    else:
        changes = m["variants"][name]
        data["experiment"] = dict(
            id=name, stage=stage, kind="ppo", split="val", **m["stages"][stage]
        )
    for key, value in changes.items():
        group, attr = key.split(".")
        if group not in (
            "env",
            "model",
            "ppo",
            "reward",
            "search",
            "resources",
            "motion",
        ) or attr not in data.get(group, {}):
            raise ValueError(f"unknown dimension {key}")
        data[group][attr] = copy.deepcopy(value)
    exp = data["experiment"]
    exp["changes"] = copy.deepcopy(changes)
    env, ppo, resources = data["env"], data["ppo"], data["resources"]
    if (
        env["hz"] != 50
        or env["drop_positions"] != 512
        or env["max_drops"] != 200000
        or env["wait_ticks"]
        != [(ms * env["hz"] + 500) // 1000 for ms in env["nominal_wait_ms"]]
    ):
        raise ValueError("fixed action mapping")
    if type(env["fixed_hold_ticks"]) is not int or env["fixed_hold_ticks"] not in (
        16,
        50,
    ):
        raise ValueError("unexpected fixed hold")
    if env["fixed_hold_ticks"] != 16 and (
        exp["kind"] != "ppo"
        or env["hold_mode"] != "fixed_drop"
        or ppo["discount"] != "time"
        or data["model"]["curriculum"] != "C0"
        or data["model"]["imitation"]
        or name in m.get("ppo_finetune", [])
    ):
        raise ValueError("long fixed hold is a training-only timing control")
    if (
        env["hold_mode"] not in ("fixed_drop", "drop_wait")
        or min(env["max_consecutive_waits"], env["max_decisions"], env["max_ticks"]) < 1
    ):
        raise ValueError("invalid horizon")
    if env["hold_mode"] == "drop_wait" and (
        ppo["discount"] != "time" or not ppo["reference_ticks"]
    ):
        raise ValueError("time-aware GAE requires measured duration")
    if (
        resources["min_disk_gib"] != 30
        or resources["trainer_slots"] != 1
        or not 1 <= resources["workers"] <= 4
        or resources["threads"] != 1
        or resources["device"] not in ("mps", "cpu")
    ):
        raise ValueError("study safety profile")
    if exp["kind"] == "capture" or (
        exp["kind"] == "motion" and exp["split"] == "test_locked"
    ):
        if (
            exp["split"] != "test_locked"
            or exp["workers"] != 1
            or not 1 <= exp["n"] <= 60
            or not 5 <= exp["per"] <= 50
            or exp["n"] * exp["per"] > 1200
            or type(exp["collection_seed"]) is not int
            or not 0 < exp["collection_seed"] < 2**31
            or exp["collection_seed"] in data["seeds"].values()
            or exp["collection_seed"] in data["seeds"]["train"]
            or any(
                k != name
                and v["kind"] in ("capture", "decisions")
                and v.get("collection_seed") == exp["collection_seed"]
                for k, v in m["measurements"].items()
                if exp["kind"] == "capture"
            )
        ):
            raise ValueError("invalid independent holdout")
    if exp["kind"] == "diagnostics":
        if "choice_radius" in exp and (
            type(exp["choice_radius"]) not in (int, float)
            or not 0 < exp["choice_radius"] <= 0.5
            or exp["split"] != "val"
            or env["hold_mode"] != "fixed_drop"
            or "training_collection" in exp
        ):
            raise ValueError("invalid choice diagnostic")
        lags = exp.get("track_after_drops", [])
        if (
            not isinstance(lags, list)
            or not 1 <= len(lags) <= 8
            or any(type(n) is not int or not 1 <= n <= 200 for n in lags)
            or sorted(set(lags)) != lags
        ):
            raise ValueError("invalid movement reporting times")
        if "training_collection" in exp:
            key = exp["training_collection"]
            if (
                m["measurements"][key]["kind"] != "rare"
                or exp["split"] != "train"
                or env["hold_mode"] != "fixed_drop"
            ):
                raise ValueError("requires a registered training cohort")
            cohort = resolve(m, key, "benchmark")["experiment"]
            if exp["max_games"] != cohort["n"]:
                raise ValueError("all selected training games required")
            # Keep the exact trajectory references in the resolved manifest.
            for k in ("n", "per", "base", "independent_camera", "sources"):
                exp[k] = copy.deepcopy(cohort[k])
    if exp["kind"] == "actor":
        from .freeze import check_lock

        check_lock(data)
    if exp["kind"] == "supplement":
        import re

        if (
            exp["split"] != "val"
            or exp["workers"] != 1
            or data["model"]["observation"] != "estimated"
            or not 1 <= exp["epochs"] <= 30
            or not 1 <= exp["steps"] <= 200
            or not 1 <= exp["interval"] <= exp["epochs"]
            or exp["batch"] not in (2, 4, 8)
            or not 1 <= exp["block"] <= 64
            or not 0 < exp["lr"] <= 0.003
            or not 0 <= exp["backbone_factor"] <= 1
            or not 0 <= exp["weight_decay"] <= 0.01
            or not 0 < exp["grad_clip"] <= 5
            or not 1 <= exp["high_weight"] <= 10
            or not 0 <= exp["max_f1_loss"] <= 0.01
            or not 0 <= exp["max_small_loss"] <= 0.02
            or not 2 <= exp["min_games"] <= 20
            or not 4 <= exp["min_support"] <= 80
            or not 0.7 <= exp["min_recall"] <= 1
            or not 0.7 <= exp["min_precision"] <= 1
            or not re.fullmatch("a[a-f0-9]{24}", exp["dataset"])
            or not re.fullmatch("nm-rare-[a-z0-9-]+", exp["collection"])
            or any(
                not re.fullmatch("[a-f0-9]{64}", exp[k]) for k in ("detector", "base")
            )
            or m["measurements"][exp["collection"][3:]]["kind"] != "rare"
        ):
            raise ValueError("invalid mixed camera training")
    if exp["kind"] == "rare":
        import re

        if (
            exp["split"] != "val"
            or exp["workers"] != 1
            or not 2 <= exp["n"] == len(exp["sources"]) <= 40
            or not 3 <= exp["per"] <= 24
            or exp["n"] * exp["per"] > 400
            or data["model"]["observation"] != "estimated"
            or not re.fullmatch("[a-f0-9]{64}", exp["base"])
            or {t["split"] for t in exp["sources"]} != {"train", "val"}
            or len({t["trajectory"] for t in exp["sources"]}) != exp["n"]
            or any(
                set(t) != {"id", "hash", "trajectory", "split", "selection"}
                or t["selection"] not in ("first_top", "best_top")
                or not re.fullmatch("a[a-f0-9]{24}", t["id"])
                or any(
                    not re.fullmatch("[a-f0-9]{64}", t[k])
                    for k in ("hash", "trajectory")
                )
                for t in exp["sources"]
            )
            or any(
                not 1 <= n <= 100 or root <= 0 for root, n in exp["independent_camera"]
            )
        ):
            raise ValueError("invalid training replay selection")
    if exp["kind"] in ("decisions", "sensor", "response"):
        if (
            exp["split"] != "val"
            or data["model"]["observation"] != "estimated"
            or exp["workers"] != 1
            or not 1 <= exp["n"] <= 40
            or not 1 <= exp["per"] <= 20
            or exp["per"] * exp["n"] > 400
        ):
            raise ValueError("invalid policy response study")
        if "dynamics" in exp or "motion_sha" in exp:
            import re

            if exp["kind"] == "sensor" and "dynamics" in exp:
                pins = exp["dynamics"]
                ids = (pins["head"], pins["capture"])
                hashes = (
                    pins["hash"],
                    pins["observations"],
                    pins["capture_sha"],
                    exp["detector"],
                    exp["source"],
                )
            elif exp["kind"] == "response" and "motion_sha" in exp:
                ids = ()
                hashes = (exp["motion_sha"], exp["detector"], exp["observations"])
            else:
                raise ValueError("unexpected decision motion configuration")
            if any(not re.fullmatch("a[a-f0-9]{24}", v) for v in ids) or any(
                not re.fullmatch("[a-f0-9]{64}", v) for v in hashes
            ):
                raise ValueError("invalid decision motion pins")
    if exp["kind"] == "motion":
        motion = exp["motion"] = data.pop("motion")
        if "detector_variant" in exp:
            import re

            choice = exp["detector_variant"]
            trial = exp["comparison"] = copy.deepcopy(m["detector_comparison"])
            capture = m["measurements"][trial["capture"]]
            # Include every other frozen camera block and the decisions used
            # to debug the saved launch indicator. Pin this in both manifests.
            protected = sorted(
                [v["collection_seed"], v["n"]]
                for k, v in m["measurements"].items()
                if k != trial["capture"] and v["kind"] in ("capture", "decisions")
            )
            if (
                choice not in ("ordinary", "mixed")
                or name != "p-" + choice + "-locked"
                or data["model"]["observation"] != "estimated"
                or motion["inference_device"] != "cpu"
                or motion["history"] != 4
                or sorted(trial["excluded_camera"]) != protected
                or trial["ordinary"]["checkpoint"] == trial["mixed"]["checkpoint"]
                or trial["ordinary"]["dataset"] == trial["mixed"]["dataset"]
                or exp["method"] != "cnn"
                or exp["split"] != "test_locked"
                or motion["train"]
                or motion["fit_device"] != "cpu"
                or capture["kind"] != "capture"
                or any(
                    exp[k] != capture[k]
                    for k in ("collection_seed", "split", "n", "per")
                )
                or any(
                    root == exp["collection_seed"] or not 1 <= n <= 100
                    for root, n in trial["excluded_camera"]
                )
                or any(
                    not re.fullmatch("a[0-9a-f]{24}", trial[group][k])
                    for group in ("ordinary", "mixed")
                    for k in ("dataset", "checkpoint")
                )
                or any(
                    not re.fullmatch("[0-9a-f]{64}", trial[group][k])
                    for group in ("ordinary", "mixed")
                    for k in ("source", "detector")
                )
                or trial["ordinary"]["detector"] == trial["mixed"]["detector"]
                or trial["ordinary"]["source"] == trial["mixed"]["source"]
            ):
                raise ValueError("invalid locked detector comparison")
            exp["frozen"] = {k: trial[choice][k] for k in ("source", "detector")}
        if (
            motion["history"] not in (4, 8)
            or motion["stride"] != 2
            or motion["patch"] % 8
            or motion["fit_device"] not in ("cpu", "mps")
            or motion["inference_device"] not in ("cpu", "mps")
            or not 1 <= motion["epochs"] <= 30
            or not 1 <= motion["batch"] <= 128
            or exp["split"] not in ("val", "test_locked")
            or (
                exp["split"] == "test_locked"
                and "detector_variant" not in exp
                and (
                    motion["train"]
                    or exp["method"] != "direct"
                    or set(exp.get("frozen", {})) != {"motion", "source", "detector"}
                    or any(len(h) != 64 for h in exp["frozen"].values())
                )
            )
            or exp["method"] not in ("cnn", "track", "direct")
        ):
            raise ValueError("invalid motion experiment")
    if exp["kind"] in ("teacher", "imitation"):
        if (
            exp["split"] != "teacher"
            or not 1 <= exp["workers"] <= 4
            or env["hold_mode"] != "fixed_drop"
        ):
            raise ValueError("exclusive teacher split required")
        if exp["kind"] == "teacher" and (
            not 10 <= exp["n"] <= 50
            or exp["n"] % 10
            or not 0.1 <= exp["tau"] <= 1
            or exp["criterion"] not in ("score", "strategy")
        ):
            raise ValueError("invalid teacher settings")
        if exp["kind"] == "imitation" and (
            not 1 <= exp["epochs"] <= 32
            or not 1 <= exp["batch"] <= 64
            or not 0 <= exp["value_coef"] <= 1
            or not 0 < exp["lr"] <= 0.01
        ):
            raise ValueError("invalid imitation settings")
    arch = data["model"]
    if exp["kind"] == "ppo":
        query = arch["head"]
        if (query in ("pooled", "action_query")) == arch["cache_spatial"] or (
            query in ("surface_query", "action_query")
            and arch["encoder"] != "transformer"
        ):
            raise ValueError("inconsistent policy head and spatial cache")
    value_context = data["model"].get("value_context", "pooled")
    if value_context not in ("pooled", "surface") or (
        value_context == "surface" and data["model"]["encoder"] != "existing"
    ):
        raise ValueError("surface value requires a spatial policy")
    if exp["kind"] == "ppo":
        schedule = data["model"]["curriculum"]
        if schedule not in ("C0", "C1", "C2"):
            raise ValueError("unknown curriculum")
        if schedule == "C2":
            import re

            a = exp["adaptive"] = copy.deepcopy(m["adaptive_curriculum"])
            if (
                not re.fullmatch("a[0-9a-f]{24}", a["dataset"])
                or not re.fullmatch("j[0-9a-f]{16}", a["training"])
                or not re.fullmatch("[0-9a-f]{64}", a["source"])
                or any(
                    type(a[k]) is not int
                    for k in ("window", "every", "mid_drops", "late_drops")
                )
                or not 8 <= a["every"] <= a["window"] <= 512
                or not 0 < a["mid_drops"] < a["late_drops"] <= 2000
                or not 0 < a["late_rate"] <= a["mid_rate"] <= 1
                or any(
                    len(mix) != 3
                    or any(not 0 <= p <= 1 for p in mix)
                    or abs(sum(mix) - 1) > 1e-9
                    or mix[0] < 0.5
                    for mix in (a["mid_mix"], data["model"]["mixture"])
                )
                or a["mid_mix"][2] != 0
                or env["hold_mode"] != "fixed_drop"
                or data["model"]["observation"] != "oracle"
                or data["model"]["head"] != "surface"
                or data["model"]["encoder"] != "existing"
                or data["model"]["feature_set"] != "F1"
                or data["model"]["strategy"] != "S0"
                or data["model"]["auxiliary"] != "H0"
                or value_context != "pooled"
            ):
                raise ValueError("invalid adaptive curriculum")
        mass = ppo.get("initial_wait_mass", 0)
        if not 0 <= mass <= 0.25 or (
            mass
            and (
                env["hold_mode"] != "drop_wait"
                or data["model"]["imitation"]
                or name in m.get("ppo_finetune", [])
            )
        ):
            raise ValueError(
                "initial wait mass requires an uninitialized drop/wait model"
            )
        if name in m.get("ppo_finetune", []):
            model = data["model"]
            if (
                model["imitation"]
                or model["curriculum"] != "C0"
                or model["observation"] not in ("oracle", "noisy_oracle")
            ):
                raise ValueError("incompatible PPO initialization")
            exp.update(initialization="ppo", validation_observation="oracle")
        if data["model"]["imitation"] and (
            data["model"]["observation"] != "oracle"
            or data["model"]["curriculum"] != "C0"
        ):
            raise ValueError("one pretraining hypothesis per arm")
        batch = ppo["envs"] * ppo["horizon"]
        if exp["budget"] % batch or batch % ppo["minibatch"]:
            raise ValueError("budget must contain complete rollouts and minibatches")
        exp["rollouts"] = exp["budget"] // batch
        if ppo["cycle_aware"]:
            from math import ceil

            minimum = ppo["horizon"] - ppo["cycle_tail"]
            if (
                minimum < ppo["interval_recheck"]
                or (ppo["interval_recheck"] * ppo["envs"]) % ppo["minibatch"]
            ):
                raise ValueError("invalid collection bounds")
            exp["rollouts"] = ceil(exp["budget"] / (minimum * ppo["envs"]))
    return data


def register_studies(register):
    m = matrix()
    for name in m["measurements"]:
        study = resolve(m, name, "benchmark")
        e = study["experiment"]
        kind = e["kind"]
        if kind in ("diagnostics", "web_diagnostics"):
            browser = kind == "web_diagnostics"
            training = not browser and "training_collection" in e
            if browser and (e["suite"] != "web-validation" or e["suite_seed"] != 28131):
                raise ValueError("unexpected web cohort")
            if (
                e["split"] != ("train" if training else "val")
                or e["workers"] != 1
                or not 1 <= e["max_games"] <= 100
            ):
                raise ValueError("diagnostic cohort")
            register(
                "nm-" + name,
                "rl_eval",
                profile=m["profile"],
                workers=1,
                threads=1,
                rss=820,
                disk=56,
                seconds=e["seconds"],
                episodes=e["max_games"],
                seed=m["seeds"]["audit" if training else e["split"]],
                study=study,
                requires="vision-data"
                if training
                else "web-record"
                if browser
                else "study-trace",
                **({"windows": e["n"] * e["per"]} if training else {}),
                trace_diagnostics=True,
                browser_diagnostics=browser,
            )
            continue
        if kind == "teacher":
            register(
                "nm-" + name,
                "mcts_benchmark",
                profile=m["profile"],
                workers=e["workers"],
                threads=1,
                rss=1500,
                disk=160,
                seconds=e["seconds"],
                episodes=e["n"],
                seed=m["seeds"]["teacher"],
                variant=e["criterion"],
                study=study,
            )
            continue
        if kind == "imitation":
            gpu = study["resources"]["device"] == "mps"
            register(
                "nm-" + name,
                "imitation_train",
                profile=m["profile"],
                workers=1,
                threads=1,
                rss=1650,
                disk=80,
                gpu=gpu,
                driver=1900 if gpu else 0,
                seconds=e["seconds"],
                epochs=e["epochs"],
                seed=m["seeds"]["train"][0],
                requires="search-data",
                resumable=True,
                study=study,
                device=study["resources"]["device"],
                head=study["model"]["head"],
                patience=e["patience"],
                batch=e["batch"],
                lr=e["lr"],
                rank_coef=0.0,
                value_coef=e["value_coef"],
            )
            continue
        if kind == "supplement":
            gpu = study["resources"]["device"] == "mps"
            register(
                "nm-" + name,
                "perception_train",
                profile=m["profile"],
                workers=1,
                threads=3,
                rss=1650,
                disk=82,
                seconds=e["seconds"],
                gpu=gpu,
                driver=1800 if gpu else 0,
                epochs=e["epochs"],
                seed=m["seeds"]["perception"],
                resumable=True,
                requires="rare-both",
                web_view=True,
                study=study,
                device=study["resources"]["device"],
                supplement=True,
            )
            continue
        if kind in ("decisions", "rare"):
            size = e["n"] * e["per"]
            register(
                "nm-" + name,
                "perception_capture",
                profile=m["profile"],
                workers=1,
                threads=3,
                rss=3140,
                disk=90 + size * 2,
                seconds=e["seconds"],
                episodes=e["n"],
                seed=e["collection_seed"]
                if kind == "decisions"
                else m["seeds"]["perception"],
                resumable=True,
                study=study,
                requires="actor-model" if kind == "decisions" else "vision-data",
                windows=size,
                windows_per_episode=e["per"],
                web_view=True,
                **(
                    dict(actor_capture=True, decision_only=True)
                    if kind == "decisions"
                    else dict(rare_capture=True)
                ),
            )
            continue
        if kind in ("sensor", "response"):
            register(
                "nm-" + name,
                "perception_eval" if kind == "sensor" else "rl_eval",
                profile=m["profile"],
                workers=1,
                threads=2 if kind == "sensor" else 1,
                rss=1240,
                disk=64,
                seconds=e["seconds"],
                episodes=e["n"],
                seed=e["collection_seed"],
                study=study,
                requires="decisions-cnn" if kind == "sensor" else "decisions-actor",
                paired_screen=True,
            )
            continue
        if kind == "capture":
            size = e["n"] * e["per"]
            register(
                "nm-" + name,
                "perception_capture",
                profile=m["profile"],
                workers=1,
                threads=3,
                rss=3000,
                disk=90 + size * 9 // 10,
                seconds=e["seconds"],
                episodes=e["n"],
                seed=e["collection_seed"],
                resumable=True,
                windows=size,
                windows_per_episode=e["per"],
                web_view=True,
                test_only=True,
                study=study,
            )
            continue
        if kind == "motion":
            cfg = e["motion"]
            gpu = "mps" in (cfg["inference_device"], cfg["fit_device"])
            register(
                "nm-" + name,
                "perception_train" if cfg["train"] else "perception_eval",
                profile=m["profile"],
                workers=1,
                threads=2,
                rss=1750 if cfg["train"] else 1100,
                disk=60,
                seconds=e["seconds"],
                gpu=gpu,
                driver=1600 if gpu else 0,
                epochs=cfg["epochs"] if cfg["train"] else None,
                seed=m["seeds"]["perception"],
                requires="detector-test"
                if "detector_variant" in e
                else "motion-test"
                if e["split"] == "test_locked"
                else "vision-both",
                web_view=True,
                study=study,
                split=e["split"],
                device="mps" if gpu else "cpu",
                motion=True,
            )
            continue
        if kind not in ("search", "speed", "actor"):
            raise ValueError("benchmark kind")
        register(
            "nm-" + name,
            "mcts_benchmark" if kind == "search" else "rl_eval",
            profile=m["profile"],
            workers=e["workers"],
            threads=1,
            rss=1400,
            disk=64,
            seconds=e["seconds"],
            episodes=e["n"],
            seed=m["seeds"][e["split"]],
            requires=None
            if kind == "search"
            else (
                "noise-actor"
                if study["model"]["observation"] == "noisy_oracle"
                else "actor-model"
            ),
            study=study,
        )
    for name in m["enabled"]:
        for stage in m["stages"]:
            study = resolve(m, name, stage)
            r, p, model, e = [
                study[k] for k in ("resources", "ppo", "model", "experiment")
            ]
            measured = model["observation"] == "noisy_oracle"
            register(
                "nm-" + name + "-" + stage,
                "rl_train",
                profile=m["profile"],
                gpu=r["device"] == "mps",
                workers=min(r["workers"], p["envs"]),
                threads=r["threads"],
                rss=r["trainer_rss_mib"],
                driver=r["driver_mib"],
                disk=r["disk_mib"],
                seconds=e["seconds"],
                steps=e["rollouts"],
                seed=m["seeds"]["train"][0],
                resumable=True,
                requires="search-model"
                if model["imitation"]
                or (e.get("initialization") == "ppo" and not measured)
                else "noise-both"
                if measured
                else (
                    "training-games" if model["curriculum"] in ("C1", "C2") else None
                ),
                study=study,
                device=r["device"],
                head=model["head"],
                stage=stage,
                measured=measured,
                cache_spatial=model["cache_spatial"],
                val_games=e["val_games"],
                **{
                    k: p[k]
                    for k in (
                        "envs",
                        "horizon",
                        "updates",
                        "minibatch",
                        "gamma",
                        "entropy",
                        "lr",
                        "reward_scale",
                    )
                },
            )


def fingerprint(req):
    # A fresh UI request ID, submission time or control identity is not a new trial.
    record = req.model_dump(
        exclude={"idempotency_key", "job_id", "created_at_utc", "requested_by"}
    )
    record["depends_on"] = sorted(record["depends_on"])
    return digest_obj(record)


def manifest(c):
    from .worker import read

    inputs = read(c.path / "inputs.json")
    details = c.options["study"]
    path = c.path / "manifest.json"
    meta = dict(
        schema="experiment-manifest-v1",
        config_hash=c.req.config_hash,
        resolved=details,
        request=c.req.model_dump(),
        fingerprint=fingerprint(c.req),
        git=c.req.git_commit,
        native=read(ROOT / "build/complete/built.json"),
        environment_sha256=digest(CLASSIC),
        lock_sha256=digest(PROJECT / "uv.lock"),
        versions=dict(
            python=sys.version.split()[0],
            macos=platform.mac_ver()[0],
            arch=platform.machine(),
            torch=version("torch"),
            numpy=version("numpy"),
        ),
        seeds=dict(**details["seeds"], run=c.req.seed),
        inputs={
            k: {a: v[a] for a in ("job", "kind", "id", "hash")}
            for k, v in inputs.items()
        },
        artifacts=dict(
            events="jobs.sqlite3/events",
            metrics="epochs.jsonl",
            telemetry="resource.jsonl",
            summary="result.json",
        ),
        observation=details["model"]["observation"],
        actions="classic-512-v1"
        + ("-wait5" if details["env"]["hold_mode"] == "drop_wait" else ""),
    )
    if path.exists():
        if read(path) != meta:
            raise ValueError("provenance changed during resume")
    else:
        write_json(path, meta)
    c.output("manifest", "manifest.json")


def report(c, result, elapsed):
    exp = c.options["study"]["experiment"]
    lines = [
        f"# {c.req.config_id} · {c.req.job_id}",
        "",
        f"Revision `{c.req.git_commit}`  ",
        f"Run fingerprint `{fingerprint(c.req)}`  ",
        f"Stage {exp['stage']} · split {exp['split']} · seed {c.req.seed} · {elapsed:.2f} s",
        "",
        "See manifest.json for resolved parameters and input hashes. The runtime ledger contains guard events and final status.",
        "",
        "| Measure | Result |",
        "|---|---:|",
    ]
    for k, v in sorted(result.items()):
        if isinstance(v, (bool, str, int, float)) or v is None:
            lines.append(f"| {k} | {v if v is not None else '—'} |")
    (c.path / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    c.output("report", "report.md")
