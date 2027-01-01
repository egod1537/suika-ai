"""Versioned recipes. No client-controlled command, path, flags or environment."""

from perception.data.schemas import digest

from .contracts import MIB, Limits, Request, Resources, Selection, digest_obj, utc
from .paths import PROJECT, REPO
from .strategy import register_strategy
from .studies import CLASSIC, register_studies

RECIPES = {}


def register(
    key,
    kind,
    *,
    workers=1,
    threads=1,
    gpu=False,
    rss=600,
    disk=128,
    driver=1100,
    seconds=600,
    steps=None,
    epochs=None,
    episodes=None,
    profile="independent64",
    seed=28131,
    resumable=False,
    requires=None,
    **options,
):
    if key in RECIPES:
        raise ValueError("duplicate config")
    resources = Resources(
        cpu_workers=workers,
        cpu_threads_per_worker=threads,
        gpu_slots=int(gpu),
        estimated_rss_bytes=rss * MIB,
        estimated_driver_bytes=driver * MIB if gpu else 0,
        estimated_disk_bytes=disk * MIB,
        queue_limit=min(16, workers * 2),
    )
    limits = Limits(
        max_wall_seconds=seconds,
        max_steps=steps,
        max_epochs=epochs,
        max_episodes=episodes,
    )
    RECIPES[key] = dict(
        job_type=kind,
        config_id=key,
        profile_id=profile,
        resources=resources.model_dump(),
        limits=limits.model_dump(),
        seed=seed,
        resumable=resumable,
        requires=requires,
        options=options,
    )


for full in (False, True):
    register(
        "native-full" if full else "native-core",
        "build",
        workers=2,
        rss=2360,
        disk=3900 if full else 850,
        seconds=3600 if full else 900,
        full=full,
        resumable=True,
    )
register(
    "native-incremental",
    "build",
    workers=2,
    threads=1,
    rss=2360,
    disk=768,
    seconds=1200,
    full=True,
    incremental=True,
    resumable=True,
)
register(
    "nm-mps-check",
    "test",
    gpu=True,
    threads=1,
    driver=1400,
    rss=1500,
    disk=180,
    seconds=420,
    suite="study",
)
register("runtime-check", "test", rss=400, seconds=180, suite="runtime")
register(
    "native-check", "test", threads=2, rss=1600, disk=450, seconds=900, suite="native"
)
register(
    "perception-check",
    "test",
    threads=3,
    rss=1600,
    disk=640,
    seconds=900,
    suite="perception",
)
register(
    "continuity",
    "test",
    rss=120,
    suite="continuity",
    resumable=True,
    steps=40,
    seconds=120,
)
register(
    "mps-check",
    "test",
    threads=3,
    gpu=True,
    driver=350,
    rss=660,
    suite="mps",
    seconds=180,
)
register("ui-production", "build", threads=2, rss=1300, disk=750, seconds=600, web=True)
register("dashboard-check", "test", rss=400, suite="dashboard", seconds=300)
for w in (1, 2, 4, 6, 8):
    register(
        f"capture-sweep-{w}",
        "perception_capture",
        workers=w,
        rss=200 + 160 * w,
        profile="display-v2",
        disk=180,
        windows=240,
        episodes=12,
        seed=9372,
        resumable=True,
    )
for n in (1000, 10000):
    register(
        f"capture-{n}",
        "perception_capture",
        workers=2,
        rss=560,
        profile="display-v2",
        seed=43121,
        seconds=1800,
        disk=256 if n == 1000 else 1150,
        windows=n,
        episodes=n // 20,
        resumable=True,
    )
for stage in ("batch", "100", "pilot", "train"):
    register(
        "cnn-" + stage,
        "perception_train",
        threads=3,
        gpu=True,
        rss=900,
        disk=2304,
        seconds={"batch": 180, "100": 600, "pilot": 600, "train": 3600}[stage],
        steps={"batch": 1, "100": 100, "pilot": 64, "train": None}[stage],
        epochs=30,
        seed=41,
        profile="display-v2",
        resumable=stage in ("100", "train"),
        stage=stage,
        requires="vision-data",
    )
for key, width, augment in (
    ("128", 128, True),
    ("plain", 128, False),
    ("256", 256, True),
    ("384", 384, True),
):
    register(
        "cnn-compare-" + key,
        "perception_train",
        threads=3,
        gpu=True,
        rss=1200 if width == 128 else 2220,
        driver=1200 if width == 128 else 2600,
        disk=2200,
        profile="display-v2",
        seed=41,
        seconds=1800,
        epochs=4,
        requires="vision-data",
        stage="train",
        resumable=True,
        size=[width, width * 3 // 2],
        batch=2,
        augment=augment,
        small_only=True,
    )
register(
    "cnn-public",
    "perception_train",
    threads=3,
    gpu=True,
    rss=1180,
    driver=720,
    disk=2304,
    profile="display-v2",
    seed=41,
    seconds=3600,
    epochs=8,
    requires="vision-data",
    stage="train",
    resumable=True,
)
register(
    "cnn-val",
    "perception_eval",
    threads=3,
    rss=1050,
    profile="display-v2",
    seconds=1200,
    requires="vision-both",
    split="val",
    resumable=True,
)


for n in (1000, 10000):
    register(
        f"capture-public-{n}",
        "perception_capture",
        workers=2,
        rss=570,
        profile="display-v2",
        seed=54191,
        seconds=1800,
        disk=256 if n == 1000 else 1150,
        windows=n,
        episodes=n // 20,
        resumable=True,
        independent=True,
    )
register("planning-check", "test", threads=1, rss=600, seconds=300, suite="planning")
register("sim-contract", "mcts_benchmark", seconds=300, mode="verify", rss=220)
for w in (1, 2, 4, 6, 8):
    register(
        f"sim-sweep-{w}",
        "mcts_benchmark",
        workers=w,
        seconds=300,
        rss=100 + 80 * w,
        mode="sweep",
    )
    register(
        f"root-sweep-{w}",
        "mcts_benchmark",
        workers=w,
        seconds=300,
        rss=100 + 90 * w,
        mode="roots",
    )
for name in ("random", "heuristic", "greedy", "mc2", "mcts"):
    register(
        "smoke-" + name,
        "mcts_benchmark",
        workers=2,
        rss=340,
        seconds=1200,
        episodes=20,
        mode="score",
        agent=name,
        resumable=True,
        budget=16,
        width=8,
        horizon=2,
    )
    register(
        "validate-" + name,
        "mcts_benchmark",
        workers=2,
        rss=340,
        seconds=3600,
        episodes=100,
        mode="score",
        agent=name,
        resumable=True,
        budget=16,
        width=8,
        horizon=2,
    )


for device in ("cpu", "mps"):
    for stage in ("batch", "smoke", "100", "pilot", "query", "teacher"):
        is_batch = stage == "batch"
        is_smoke = stage == "smoke"
        is_short = stage == "100"
        # Steps in the PPO recipe are complete policy versions. Each full
        # rollout contains 8 x 128 transitions, yielding 100352 at 98 versions.
        register(
            "ppo-" + device + "-" + stage,
            "rl_train",
            workers=2,
            threads=1,
            gpu=device == "mps",
            rss=810,
            driver=420,
            disk=180,
            seconds=180 if is_batch else 600 if is_smoke or is_short else 3600,
            steps=1 if is_batch else 4 if is_smoke else 5 if is_short else 98,
            seed=41,
            resumable=True,
            requires="search-model" if stage == "teacher" else None,
            head="query" if stage in ("query", "teacher") else "flat",
            device=device,
            envs=8,
            horizon=16 if is_batch else 80 if is_short else 128,
            updates=1 if is_batch else 4,
            val_games=4 if is_batch else 8,
            stage=stage,
        )
for suite in ("validation", "test"):
    for variant in ("observable", "oracle", "sample"):
        register(
            "actor-" + suite + "-" + variant,
            "rl_eval",
            workers=1,
            rss=570,
            seconds=600,
            episodes=100,
            resumable=True,
            requires="actor-model",
            suite=suite,
            observable=variant != "oracle",
            stochastic=variant == "sample",
        )


for variant in ("test", "blur", "contrast", "jpeg", "occlusion"):
    register(
        "cnn-" + variant,
        "perception_eval",
        threads=2,
        rss=820,
        profile="display-v2",
        seconds=1800,
        disk=192,
        requires="vision-both",
        split="test" if variant == "test" else "val",
        resumable=True,
        distortion="clean" if variant == "test" else variant,
        limit=1000 if variant == "test" else 240,
    )


register(
    "profile-loop",
    "profile_capture",
    rss=230,
    seconds=300,
    batch=192,
    reps=12,
    instrument=False,
)
register(
    "profile-cpu",
    "profile_capture",
    rss=230,
    seconds=240,
    batch=64,
    reps=6,
    instrument=True,
)


register(
    "rgb-export",
    "policy_export",
    profile="display-v2",
    rss=720,
    seconds=120,
    requires="rgb-both",
)


register(
    "rgb-cpu-record",
    "policy_closed_loop_eval",
    profile="display-v2",
    workers=1,
    threads=3,
    rss=1470,
    disk=256,
    episodes=1,
    seconds=600,
    requires="bundle-model",
    resumable=True,
    suite="showcase",
    seed=14239,
    device="cpu",
    record=True,
)


for device in ("cpu", "mps"):
    for stage, suite, n in (
        ("smoke", "validation", 3),
        ("pilot", "validation", 20),
        ("validation", "validation", 100),
        ("test", "test", 100),
    ):
        register(
            f"rgb-{device}-{stage}",
            "policy_closed_loop_eval",
            profile="display-v2",
            workers=1,
            threads=2,
            rss=1220,
            driver=540,
            gpu=device == "mps",
            disk=112,
            episodes=n,
            seconds=300 if n == 3 else 1200 if n == 20 else 3600,
            requires="bundle-model",
            resumable=True,
            suite=suite,
            device=device,
        )


for device in ("cpu", "mps"):
    register(
        "ppo-" + device + "-query-long",
        "rl_train",
        workers=2,
        threads=1,
        gpu=device == "mps",
        rss=830,
        driver=460,
        disk=210,
        seconds=3600,
        steps=977,
        seed=41,
        resumable=True,
        head="query",
        device=device,
        envs=8,
        horizon=128,
        updates=4,
        val_games=24,
        stage="query-long",
    )


# Admission permits exactly one independent CPU producer alongside the learner.
# Each learner first seals the complete on-policy vector before any gradient step.
for stage, steps in (("pilot", 25), ("long", 245), ("scale", 733)):
    register(
        "ppo-mps-vector-" + stage,
        "rl_train",
        workers=4,
        threads=1,
        gpu=True,
        rss=1280,
        driver=1450,
        disk=256,
        seconds=600 if stage == "pilot" else 3600,
        steps=steps,
        seed=41,
        resumable=True,
        head="query",
        device="mps",
        envs=32,
        horizon=128,
        minibatch=512,
        updates=4,
        val_games=8 if stage == "pilot" else 24,
        stage="vector-" + stage,
        partner="independent-teacher",
    )


for name, n, w in (
    ("smoke", 10, 2),
    ("pilot", 100, 3),
    ("scale", 1000, 4),
    ("paired-2", 30, 2),
    ("paired-4", 64, 4),
    ("paired-scale", 1000, 4),
):
    register(
        "teacher-" + name,
        "mcts_rollout",
        workers=w,
        rss=192 + w * 148,
        partner="independent-teacher" if name.startswith("paired-") else None,
        disk=128 + n // 2,
        seconds=180 if n <= 10 else 600 if n <= 100 else 3600,
        episodes=n,
        resumable=True,
        seed=75119,
        suite="teacher-v1",
        agent="mcts",
        collect=True,
        budget=16,
        width=8,
        horizon=2,
        c=12.0,
        common_random=True,
        tau=0.6,
    )


for device in ("cpu", "mps"):
    for stage, epochs in (
        ("smoke", 2),
        ("pilot", 16),
        ("rank", 16),
        ("flat", 16),
        ("scale", 10),
    ):
        register(
            f"imitation-{device}-{stage}",
            "imitation_train",
            epochs=epochs,
            seed=41,
            device=device,
            gpu=device == "mps",
            resumable=True,
            requires="search-data",
            head="flat" if stage == "flat" else "query",
            rank_coef=0.3 if stage == "rank" else 0.0,
            lr=3e-4,
            patience=4,
            batch=128,
            rss=940,
            driver=650,
            disk=150,
            seconds=300 if stage == "smoke" else 3600,
        )


for stage, n in (("smoke", 4), ("pilot", 98), ("long", 489)):
    register(
        "ppo-cpu-noise-" + stage,
        "rl_train",
        workers=2,
        rss=830,
        disk=210,
        seconds=3600,
        steps=n,
        seed=41,
        resumable=True,
        requires="noise-both",
        device="cpu",
        envs=8,
        horizon=128,
        head="query",
        updates=4,
        val_games=16,
        measured=True,
        stage=stage,
        lr=1e-4,
    )

for suite in ("validation", "promotion"):
    for noisy in (False, True):
        if not noisy and suite == "validation":
            continue
        register(
            "actor-" + suite + ("-measured" if noisy else "-observable"),
            "rl_eval",
            rss=590,
            seconds=600,
            episodes=100,
            resumable=True,
            requires="noise-actor" if noisy else "actor-model",
            suite=suite,
            observable=True,
            measured=noisy,
        )


for variant in ("prior", "value", "both"):
    for stage, n in (("smoke", 20), ("validation", 100), ("collect", 100)):
        collect = stage == "collect"
        register(
            f"expert-{variant}-{stage}",
            "expert_iteration",
            workers=4,
            rss=1080,
            disk=216,
            seconds=3600,
            episodes=n,
            seed=75120 if collect else 28131,
            suite="teacher-v2" if collect else "validation",
            agent="mcts",
            variant=variant,
            collect=collect,
            budget=16,
            horizon=2,
            width=8,
            c=24.0 if variant != "value" else 12.0,
            tau=0.6,
            common_random=collect,
            prior=variant != "value",
            value=variant != "prior",
            wait_ms=1.0,
            requires="search-model",
            resumable=True,
        )


for mode in ("describe", "search", "policy"):
    register("compare-" + mode, "policy_eval", rss=230, seconds=90, comparison=mode)


# Fixed work and effective batch for comparisons. Reserve the loader pool
# separately from the three compute threads, rounding up to whole slots.
for micro, loaders in ((2, 0), (4, 0), (8, 0), (4, 1), (4, 2), (8, 1), (8, 2)):
    register(
        f"cnn-tune-b{micro}-w{loaders}",
        "perception_train",
        threads=3,
        workers=2 if loaders else 1,
        gpu=True,
        rss=880 + micro * 52 + loaders * 410,
        driver=620 + micro * 68,
        disk=320,
        seconds=300,
        steps=40,
        epochs=2,
        profile="display-v2",
        seed=41,
        stage="pilot",
        requires="vision-data",
        loader_workers=loaders,
        batch=micro,
        small_only=True,
    )
for w in (1, 2, 4, 6, 8):
    register(
        "public-sweep-" + str(w),
        "perception_capture",
        profile="display-v2",
        workers=w,
        rss=100 + 200 * w,
        disk=180,
        seconds=180,
        windows=480,
        episodes=24,
        seed=9372,
        independent=True,
        resumable=True,
    )
for parallel in (False, True):
    prefix = "overlap-" if parallel else "serial-"
    register(
        prefix + "producer",
        "perception_capture",
        profile="display-v2",
        workers=1,
        rss=420,
        disk=300,
        seconds=180,
        windows=1000,
        episodes=50,
        seed=95621,
        independent=True,
        resumable=True,
        overlap=parallel,
    )
    register(
        prefix + "learner",
        "perception_train",
        profile="display-v2",
        threads=3,
        gpu=True,
        rss=1020,
        driver=756,
        disk=320,
        seconds=300,
        steps=40,
        epochs=2,
        seed=41,
        stage="pilot",
        requires="vision-data",
        loader_workers=0,
        batch=2,
        small_only=True,
        overlap=parallel,
    )


def input_kinds(item):
    """Catalog, preflight and store must agree on the artifact type in each slot."""
    return {
        None: {},
        "vision-data": {"dataset": "vision-dataset"},
        "vision-both": {"dataset": "vision-dataset", "checkpoint": "vision-model"},
        "rare-both": {"dataset": "vision-rare", "checkpoint": "vision-model"},
        "motion-test": {"dataset": "vision-holdout", "checkpoint": "motion-model"},
        "detector-test": {"dataset": "vision-holdout", "checkpoint": "vision-model"},
        "decisions-cnn": {"dataset": "vision-decisions", "checkpoint": "vision-model"},
        "decisions-actor": {"dataset": "screen-states", "checkpoint": "actor"},
        "search-data": {"dataset": "search-dataset"},
        "search-model": {"checkpoint": "search-model"},
        "ppo-run": {"checkpoint": "latest"},
        "milestone-index": {"checkpoint": "checkpoint-index"},
        "high-actor": {"dataset": "high-stage", "checkpoint": "actor"},
        "actor-model": {"checkpoint": "actor"},
        "rgb-both": {"dataset": "vision-model", "checkpoint": "actor"},
        "training-games": {"dataset": "training-games"},
        "noise-actor": {"dataset": "noise-profile", "checkpoint": "actor"},
        "noise-both": {"dataset": "noise-profile", "checkpoint": "search-model"},
        "bundle-model": {"checkpoint": "policy-bundle"},
        "web-record": {"checkpoint": "web-traces"},
        "study-film": {"checkpoint": "actor", "dataset": "scores"},
        "study-trace": {"dataset": "scores"},
        "web-recheck": {"dataset": "web-traces", "checkpoint": "policy-bundle"},
    }[item["requires"]]


register(
    "web-camera-check",
    "profile_capture",
    profile="classic512",
    workers=1,
    threads=3,
    rss=2580,
    disk=64,
    seconds=300,
    seed=42647,
    camera=True,
)


for size, per in ((100, 10), (1000, 50), (10000, 100)):
    register(
        "web-capture-" + str(size),
        "perception_capture",
        profile="classic512",
        workers=1,
        threads=3,
        rss=3000,
        disk=90 + size * 9 // 10,
        seconds=600 if size == 100 else 3600,
        episodes=size // per,
        seed=379753 if size < 10000 else 945823,
        resumable=True,
        windows=size,
        web_view=True,
        windows_per_episode=per,
    )


for size, per in ((100, 10), (10000, 100)):
    register(
        f"web-capture-mixed-{size}",
        "perception_capture",
        profile="classic512",
        workers=1,
        threads=3,
        rss=3140,
        disk=90 + size * 9 // 10,
        seconds=600 if size == 100 else 3600,
        episodes=size // per,
        seed=167183 if size == 100 else 417647,
        resumable=True,
        requires="actor-model",
        actor_capture=True,
        windows=size,
        web_view=True,
        windows_per_episode=per,
    )


for stage, steps, wall in (
    ("batch", 1, 180),
    ("100", 100, 600),
    ("pilot", 640, 600),
    ("train", None, 3600),
    ("256", None, 3600),
):
    large = stage == "256"
    register(
        "web-cnn-" + stage,
        "perception_train",
        profile="classic512",
        workers=1,
        threads=3,
        rss=2220 if large else 1290,
        driver=2700 if large else 1300,
        gpu=True,
        seconds=wall,
        disk=3250,
        epochs=20,
        steps=steps,
        seed=41,
        size=[256, 384] if large else [128, 192],
        batch=2 if large else 4,
        device="mps",
        stage="batch" if stage == "batch" else "train",
        requires="vision-data",
        resumable=stage != "batch",
        web_view=True,
        partner="web-ppo" if stage in ("train", "pilot") else None,
    )


for device in ("cpu", "mps"):
    for stage, steps, wall, envs, span in (
        ("batch", 1, 180, 8, 16),
        ("100", 5, 600, 8, 80),
        ("pilot", 98, 600, 16, 64),
        ("long", 489, 3600, 16, 128),
    ):
        register(
            f"web-ppo-{device}-{stage}",
            "rl_train",
            profile="classic512",
            gpu=device == "mps",
            workers=4,
            threads=1,
            driver=1300,
            rss=1040,
            disk=210,
            seconds=wall,
            steps=steps,
            seed=41,
            device=device,
            head="surface",
            resumable=True,
            stage=stage,
            envs=envs,
            horizon=span,
            updates=1 if stage == "batch" else 4,
            minibatch=128,
            reward_scale=48.0,
            val_games=3 if stage in ("batch", "100") else 10,
            partner="web-ppo"
            if device == "cpu" and stage in ("pilot", "long")
            else None,
        )

for stage, suite, n in (
    ("smoke", "web-validation", 20),
    ("validation", "web-validation", 100),
    ("promotion", "web-promotion", 100),
    ("test", "web-test", 100),
):
    for policy in ("random", "actor"):
        register(
            f"web-{policy}-{stage}",
            "rl_eval",
            profile="classic512",
            rss=710,
            seconds=1200,
            episodes=n,
            seed=28131,
            requires=None if policy == "random" else "actor-model",
            suite=suite,
            observable=True,
            uniform=policy == "random",
            resumable=True,
        )


for split in ("val", "test"):
    register(
        f"web-cnn-{split}",
        "perception_eval",
        threads=3,
        rss=1220,
        profile="classic512",
        seconds=1200,
        requires="vision-both",
        split=split,
        resumable=True,
        web_view=True,
    )


register(
    "web-export",
    "policy_export",
    profile="classic512",
    rss=780,
    seconds=180,
    requires="rgb-both",
)


for device in ("cpu", "mps"):
    for stage in ("validation", "promotion", "test"):
        suite = f"web-{stage}"
        for part in range(5):
            register(
                f"web-rgb-{device}-{stage}-{part + 1}",
                "policy_closed_loop_eval",
                profile="classic512",
                workers=2,
                threads=2,
                rss=3150,
                driver=720,
                gpu=device == "mps",
                disk=250,
                episodes=20,
                seconds=3300,
                requires="bundle-model",
                resumable=True,
                suite=suite,
                seed=28131,
                device=device,
                web_view=True,
                offset=20 * part,
            )
        register(
            f"web-rgb-{device}-{stage}",
            "policy_closed_loop_eval",
            profile="classic512",
            rss=940,
            seconds=180,
            episodes=100,
            requires="bundle-model",
            suite=suite,
            device=device,
            aggregate=True,
        )
    for stage, n in (("smoke", 1), ("pilot", 20)):
        register(
            f"web-rgb-{device}-{stage}",
            "policy_closed_loop_eval",
            profile="classic512",
            workers=2,
            threads=2,
            rss=3150,
            driver=720,
            gpu=device == "mps",
            disk=250,
            episodes=n,
            seconds=600 if n == 1 else 3300,
            requires="bundle-model",
            resumable=True,
            suite="web-validation",
            seed=28131,
            device=device,
            web_view=True,
        )


for stage in ("validation", "promotion", "test"):
    register(
        f"web-compare-{stage}",
        "policy_eval",
        profile="classic512",
        suite=f"web-{stage}",
        comparison="describe",
        rss=640,
        seconds=180,
    )


for variant, speed in (("typical", 1), ("high", 1), ("quick", 2), ("preview", 1)):
    register(
        "web-film-" + variant,
        "policy_closed_loop_eval",
        profile="classic512",
        workers=2,
        threads=2,
        rss=2940,
        disk=520,
        seconds=1800,
        episodes=1,
        requires="web-record",
        record=True,
        selection=variant,
        speed=speed,
        web_view=True,
    )


register(
    "web-film-study",
    "policy_closed_loop_eval",
    profile="classic512",
    workers=2,
    threads=2,
    rss=2940,
    disk=520,
    seconds=1800,
    episodes=1,
    requires="study-film",
    record=True,
    study_film=True,
    selection="validation-high",
    speed=1,
    web_view=True,
)


register(
    "web-recheck",
    "policy_closed_loop_eval",
    profile="classic512",
    workers=2,
    threads=2,
    rss=3150,
    disk=64,
    seconds=900,
    requires="web-recheck",
    recheck=True,
)


for device in ("cpu", "mps"):
    for stage, steps in (("smoke", 5), ("pilot", 98), ("long", 489)):
        register(
            f"web-ppo-{device}-noise-{stage}",
            "rl_train",
            profile="classic512",
            workers=4,
            rss=1040,
            disk=210,
            seconds=3600,
            steps=steps,
            seed=41,
            requires="noise-both",
            device=device,
            gpu=device == "mps",
            driver=1300,
            envs=16,
            horizon=64 if stage != "long" else 128,
            head="surface",
            updates=4,
            minibatch=128,
            reward_scale=48.0,
            val_games=10,
            lr=1e-4,
            measured=True,
            stage=stage,
            resumable=True,
            partner="web-ppo" if device == "cpu" else None,
        )

# The three variants share identical public observations, action and reward
# contracts. No paired CPU or browser workload is admitted during training.
for variant, head, measured in (
    ("cache", "surface", False),
    ("neighbors", "neighbors", False),
    ("neighbors-noise", "neighbors", True),
):
    for stage, steps, span, wall in (
        ("smoke", 5, 64, 180),
        ("pilot", 98, 64, 600),
        ("long", 489, 128, 3600),
    ):
        register(
            f"web-ppo-mps-{variant}-{stage}",
            "rl_train",
            profile="classic512",
            workers=4,
            rss=1320,
            disk=210,
            seconds=wall,
            steps=steps,
            seed=113 if measured else 41,
            requires="noise-both" if measured else None,
            device="mps",
            gpu=True,
            driver=1450,
            envs=16,
            horizon=span,
            head=head,
            updates=4,
            minibatch=128,
            reward_scale=48.0,
            val_games=10,
            lr=1e-4 if measured else 3e-4,
            measured=measured,
            cache_spatial=True,
            stage=stage,
            resumable=True,
        )

register(
    "web-actor-measured",
    "rl_eval",
    profile="classic512",
    rss=730,
    seconds=1200,
    episodes=100,
    seed=28131,
    requires="noise-actor",
    suite="web-validation",
    observable=True,
    measured=True,
    resumable=True,
)


register_studies(register)
register_strategy(register, RECIPES)


def recipes():
    return list(RECIPES.values())


def recipe_digest(item):
    files = [REPO / "configs/default.json"]
    if "study" in item["options"] or item["options"].get("study_film"):
        files.append(CLASSIC)
    if item["profile_id"] == "classic512":
        files += [
            REPO / "configs/steam-classic-512.json",
            PROJECT / "configs/web_classic.yaml",
        ]
    if item["profile_id"] == "display-v2":
        files.extend(
            [
                PROJECT / "configs" / q
                for q in (
                    "dataset_actual.yaml",
                    "model_baseline.yaml",
                    "train_mps_small.yaml",
                )
            ]
        )
        files.append(REPO / "configs/steam-classic.json")
    return digest_obj([item, [digest(q) for q in files]])


def plan(form: Selection, actor, sha, job_id, dataset_hash=None):
    item = RECIPES.get(form.config_id)
    if not item or form.job_type not in (None, item["job_type"]):
        raise ValueError("unknown job recipe")
    for name in ("dataset", "checkpoint"):
        if bool(getattr(form, name + "_id")) != (name in input_kinds(item)):
            raise ValueError(name + " selection")
    if item["options"].get("comparison") and len(form.depends_on) < 2:
        raise ValueError("choose two to eight 100-game evaluations")
    if item["options"].get("aggregate") and len(form.depends_on) != 5:
        raise ValueError("choose five matching web batches")
    study = item["options"].get("study")
    if study:
        exp = study["experiment"]
        if "evaluation" in study:
            source = study["evaluation"]["source"]
            if (
                form.limits
                or source
                and form.dataset_id not in ("pending", source["id"])
            ):
                raise ValueError("evaluation input and caps are locked")
        if "high" in study and form.dataset_id not in (
            "pending",
            study["high"]["dataset"],
        ):
            raise ValueError("locked diagnostic cohort")
        if "adaptive" in exp and form.dataset_id not in (
            "pending",
            exp["adaptive"]["dataset"],
        ):
            raise ValueError("fixed curriculum training source")
        if "detector_variant" in exp:
            pin = exp["comparison"][exp["detector_variant"]]
            if (
                form.checkpoint_id not in ("pending", pin["checkpoint"])
                or form.limits is not None
            ):
                raise ValueError("detector and budget are locked")
        lock = exp.get("lock")
        if lock and (
            form.checkpoint_id not in (lock["actor"], "pending")
            or form.limits is not None
        ):
            raise ValueError("actor and budget are locked")
        if study["experiment"]["kind"] in ("ppo", "imitation"):
            if form.seed is not None and form.seed not in study["seeds"]["train"]:
                raise ValueError("unregistered training seed")
        elif form.seed not in (None, item["seed"]):
            raise ValueError("seed manifest is fixed")
        if form.limits and (
            form.limits.max_steps or form.limits.max_episodes or form.limits.max_epochs
        ):
            raise ValueError("use an approved experiment budget")
    limits = item["limits"].copy()
    if form.limits:
        for k, v in form.limits.model_dump(exclude_none=True).items():
            if k == "safety_profile_id":
                continue
            if limits[k] is None or v > limits[k]:
                raise ValueError("limit exceeds profile")
            if k == "max_episodes" and item["options"].get("collect") and v < 10:
                raise ValueError("teacher needs all three episode partitions")
            if k not in (
                "max_wall_seconds",
                "max_steps",
                "max_episodes",
                "max_epochs",
            ) or (
                k == "max_episodes" and "windows" in item["options"] and v != limits[k]
            ):
                raise ValueError("limit not configurable")
            limits[k] = v
    if (
        item["job_type"] == "rl_train"
        and item["options"].get("measured")
        and limits["max_steps"] < 2
    ):
        raise ValueError("measured PPO requires a clean and a perturbed rollout")
    obj = form.model_dump() | dict(
        job_id=job_id,
        job_type=item["job_type"],
        created_at_utc=utc(),
        config_hash=recipe_digest(item),
        git_commit=sha,
        profile_id=item["profile_id"],
        seed=item["seed"] if form.seed is None else form.seed,
        dataset_hash=dataset_hash,
        requested_by=actor,
        resources=item["resources"],
        limits=limits,
    )
    return Request.model_validate(obj)
