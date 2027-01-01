"""Executes a sealed recipe in the job's own supervised process group."""

import json
import os
import shutil
import signal
import subprocess
import sys
import time
import traceback

import yaml

from perception.data.schemas import digest, write_json
from perception.training.resource_guard import classified_error

from .contracts import Progress, Request, encode, safe_id
from .paths import PROJECT, REPO, ROOT, confined, revision, run_dir
from .profiles import RECIPES, recipe_digest


def read(path):
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return {}


class Context:
    def __init__(self, j):
        self.path = run_dir(j)
        self.req = Request.model_validate_json(
            (self.path / "request.json").read_bytes()
        )
        self.params = RECIPES[self.req.config_id]
        self.options = self.params["options"]
        if (
            self.req.job_id != j
            or self.req.git_commit != revision()
            or self.req.config_hash != recipe_digest(self.params)
        ):
            raise ValueError("stale request")
        self.stage = "initializing"
        self.detail = {}
        self.count = dict(done=0, total=1, unit="job")
        self.parent = os.getppid()
        self.requested = False
        self.started = time.monotonic()
        self.last = 0
        self.files = []
        self.iteration = read(self.path / "attempt.json")["number"]
        self.resume = read(self.path / "resume.json")
        if self.resume and self.resume["request"] != digest(self.path / "request.json"):
            raise ValueError("checkpoint request mismatch")
        self.progress(self.stage, 0, 1, "job", force=True)

    def stopping(self):
        return (
            self.requested
            or os.getppid() != self.parent
            or (self.path / "stop").exists()
            or (self.path / "drain").exists()
        )

    def checkpoint(self, stage, data):
        write_json(
            self.path / "resume.json",
            dict(stage=stage, data=data, request=digest(self.path / "request.json")),
        )

    def progress(self, stage, done, total, unit, *, force=False, **detail):
        self.stage = safe_id(stage)
        self.count = Progress(done=done, total=total, unit=unit).model_dump()
        self.detail = detail
        now = time.monotonic()
        if force or now - self.last >= 1.5:
            write_json(
                self.path / "worker.json",
                dict(
                    at=time.time(),
                    pid=os.getpid(),
                    stage=stage,
                    progress=self.count,
                    metrics=detail,
                    elapsed=now - self.started,
                ),
            )
            self.last = now

    def output(self, kind, relative, shared=False):
        p = confined(self.path, relative)
        if not p.is_file():
            raise FileNotFoundError(relative)
        self.files.append(
            dict(
                kind=kind,
                path=relative,
                sha=digest(p),
                size=p.stat().st_size,
                shared=shared,
            )
        )

    def input(self, key):
        a = read(self.path / "inputs.json")[key]
        if a["id"] != getattr(self.req, key + "_id"):
            raise ValueError("artifact id changed")
        p = confined(run_dir(a["job"]), a["path"])
        if digest(p) != a["hash"]:
            raise ValueError("artifact content changed")
        return p

    def command(self, argv, stage, cwd=PROJECT):
        self.progress(stage, 0, 1, "command", force=True)
        print("launch", stage, flush=True)
        with subprocess.Popen(argv, cwd=cwd, stdin=subprocess.DEVNULL) as proc:
            while proc.poll() is None:
                if self.stopping():
                    # Send termination to our own child tree. CMake may have started a compiler.
                    import psutil

                    try:
                        p = psutil.Process(proc.pid)
                        for q in reversed(p.children(recursive=True)):
                            try:
                                q.terminate()
                            except psutil.NoSuchProcess:
                                pass
                        p.terminate()
                    except psutil.NoSuchProcess:
                        pass
                    try:
                        proc.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    self.checkpoint(stage, dict(command=stage))
                    raise InterruptedError("child drained")
                self.progress(stage, 0, 1, "command")
                try:
                    proc.wait(timeout=0.35)
                except subprocess.TimeoutExpired:
                    pass
            if proc.returncode:
                raise subprocess.CalledProcessError(proc.returncode, stage)
            self.progress(stage, 1, 1, "command", force=True)


def build(c):
    if c.options.get("web"):
        web = PROJECT / "web"
        c.command(
            ["npm", "ci", "--no-audit", "--no-fund", "--ignore-scripts"],
            "install_ui",
            web,
        )
        from research_dashboard.api import create_app

        schema = c.path / "openapi.json"
        write_json(schema, create_app().openapi())
        c.command(
            [
                str(web / "node_modules/.bin/openapi-typescript"),
                str(schema),
                "-o",
                "src/api.generated.d.ts",
            ],
            "contracts",
            web,
        )
        c.command(["npm", "run", "build"], "bundle", web)
        return dict(
            bundle_bytes=sum(
                p.stat().st_size for p in (web / "dist").rglob("*") if p.is_file()
            )
        )
    import pybind11

    full = c.options["full"]
    folder = ROOT / "build" / ("complete" if full else "core")
    target = folder / "native"
    if c.options.get("incremental") and not all(
        (folder / name).is_file() for name in ("CMakeCache.txt", "built.json")
    ):
        raise ValueError("cached full build required")
    args = [
        "cmake",
        "-S",
        str(REPO),
        "-B",
        str(folder),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DMERGE_SIM_PYTHON=ON",
        "-DBUILD_TESTING=ON",
        "-DCMAKE_POLICY_VERSION_MINIMUM=3.5",
        "-DMERGE_SIM_PHYSX=" + ("ON" if full else "OFF"),
        "-Dpybind11_DIR=" + pybind11.get_cmake_dir(),
        "-DPython_EXECUTABLE=" + sys.executable,
    ]
    if full and (ROOT / "build/core/_deps/box2d-src/CMakeLists.txt").exists():
        for dep in ("box2d", "nlohmann_json"):
            p = ROOT / "build/core/_deps" / (dep + "-src")
            if p.is_dir():
                args.append("-DFETCHCONTENT_SOURCE_DIR_" + dep.upper() + "=" + str(p))
    c.command(args, "configure")
    c.command(
        [
            "cmake",
            "--build",
            str(folder),
            "--parallel",
            str(c.req.resources.cpu_workers),
        ],
        "compile",
    )
    c.command(["ctest", "--test-dir", str(folder), "--output-on-failure"], "ctest")
    c.command(["cmake", "--install", str(folder), "--prefix", str(target)], "install")
    pkg = target / "merge_sim"
    for f in (REPO / "python/merge_sim").glob("*.py"):
        shutil.copyfile(f, pkg / f.name)
    assets = pkg / "web_assets"
    if not assets.exists():
        assets.symlink_to(
            REPO / "python/merge_sim/web_assets", target_is_directory=True
        )
    result = dict(
        full=full, sha256=digest(next(pkg.glob("_core*.so"))), commit=c.req.git_commit
    )
    write_json(folder / "built.json", result)
    return result


def tests(c):
    suite = c.options["suite"]
    if suite == "continuity":
        done = c.resume.get("data", {}).get("done", 0)
        start = done
        while done < c.req.limits.max_steps:
            c.checkpoint("continuity", dict(done=done))
            if c.stopping():
                raise InterruptedError
            time.sleep(0.25)
            done += 1
            c.progress(
                "continuity", done, c.req.limits.max_steps, "steps", force=done % 4 == 0
            )
        return dict(done=done, resumed_from=start)
    if suite == "mps":
        import torch

        from perception.training.progress import Progress
        from perception.training.train import configure

        configure("mps")
        p = Progress(c.path, "mps")
        a = torch.ones(4, device="mps", requires_grad=True)
        a.sum().backward()
        torch.mps.synchronize()
        p.send(force=True, phase="checked", step=1)
        return dict(
            device="mps",
            torch=str(torch.__version__),
            gradient=float(a.grad.sum().item()),
        )
    p = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-rs",
        "--disable-warnings",
        "--maxfail=4",
    ]
    if suite == "runtime":
        p += ["tests/runtime"]
    elif suite == "perception":
        p += ["tests", "--ignore=tests/dashboard"]
    elif suite == "dashboard":
        p += ["tests/dashboard"]
    elif suite == "native":
        build_dir = (
            ROOT
            / "build"
            / ("complete" if (ROOT / "build/complete/built.json").is_file() else "core")
        )
        c.command(
            ["ctest", "--test-dir", str(build_dir), "--output-on-failure"], "ctest"
        )
        p += [str(REPO / "tests/python")]
    elif suite == "study":
        # Keep the MPS context and the watchdog heartbeat on the same PID.
        import pytest
        import torch

        from perception.training.progress import Progress

        os.environ["SUIKA_STUDY_DEVICE"] = "mps"
        torch.set_num_threads(1)
        torch.mps.set_per_process_memory_fraction(0.4)
        beat = Progress(c.path, "mps")

        class Pulse:
            def pytest_runtest_setup(self, item):
                if c.stopping():
                    pytest.exit("stop requested")
                beat.send(phase="testing")

        code = pytest.main(
            [
                *p[3:],
                "tests/planning/test_intervals.py",
                "tests/planning/test_public_v2.py",
                "tests/unit/test_motion.py",
                "tests/unit/test_supplement.py",
            ],
            plugins=[Pulse()],
        )
        torch.mps.synchronize()
        beat.send(force=True, phase="checked")
        if c.stopping():
            raise InterruptedError("tests interrupted")
        if code:
            raise ValueError("MPS regression")
        return dict(device="mps", result="passed")
    elif suite == "planning":
        p += ["tests/planning"]
    else:
        raise ValueError("test suite")
    c.command(p, "pytest")
    return dict(suite=suite)


def capture(c):
    from perception.data.parallel import generate_parallel

    settings = yaml.safe_load((PROJECT / "configs/dataset_actual.yaml").read_bytes())
    settings.update(out=str(c.path / "data"), seed=c.req.seed)
    if c.options.get("web_view"):
        from perception.data.provider_web import configuration

        configuration(settings, c.options["windows_per_episode"])
        if c.options.get("test_only"):
            settings.update(
                test_only=True, min_free_gib=max(30, settings["min_free_gib"])
            )
        if c.options.get("decision_only"):
            settings.update(
                decision_only=True, min_free_gib=max(30, settings["min_free_gib"])
            )
        if c.options.get("rare_capture"):
            from .rare import histories

            settings.update(
                replays=histories(c), min_free_gib=max(30, settings["min_free_gib"])
            )
        if c.options.get("actor_capture"):
            actor = c.input("checkpoint")
            if (
                c.options.get("decision_only")
                and digest(actor) != c.options["study"]["experiment"]["capture_actor"]
            ):
                raise ValueError("wrong capture policy")
            settings.update(capture_actor=str(actor), actor_sha256=digest(actor))
    if c.options.get("independent"):
        settings["simulator"] = "../configs/default.json"
    result = generate_parallel(
        settings,
        c.options["windows"],
        c.req.resources.cpu_workers,
        bool(c.resume),
        control=c,
    )
    c.output(
        "vision-rare"
        if c.options.get("rare_capture")
        else "vision-decisions"
        if c.options.get("decision_only")
        else "vision-holdout"
        if c.options.get("test_only")
        else "vision-dataset",
        "data/manifest.json",
    )
    return result


def train(c):
    from perception.training.train import train as fit

    config = yaml.safe_load((PROJECT / "configs/train_mps_small.yaml").read_bytes())
    if (read(c.input("dataset")).get("source") == "web") != bool(
        c.options.get("web_view")
    ):
        raise ValueError("dataset requires its matching display recipe")
    config.update(
        dataset=str(c.input("dataset").parent),
        cache=str(ROOT / "cache"),
        output=str(c.path),
        seed=c.req.seed,
        epochs=c.req.limits.max_epochs,
    )
    for k in ("size", "augment", "batch", "workers", "preflight_steps"):
        if k in c.options:
            config[k] = c.options[k]
    if "loader_workers" in c.options:
        config["workers"] = c.options["loader_workers"]
    allocated = c.req.resources.cpu_workers * c.req.resources.cpu_threads_per_worker
    if 3 + config["workers"] > allocated or config["batch"] not in (1, 2, 4, 8, 16):
        raise ValueError("unbudgeted learner configuration")
    config["accumulate"] = 16 // config["batch"]
    if (
        c.options.get("small_only")
        and read(c.input("dataset")).get("windows", 0) > 1000
    ):
        raise ValueError("resolution pilot requires <=1000 windows")
    cfg = c.path / "fit.yaml"
    cfg.write_text(yaml.safe_dump(config))
    stage = c.options["stage"]
    latest = c.path / "latest.pt"
    if latest.exists() and (
        not c.resume or c.resume["data"].get("sha") != digest(latest)
    ):
        raise ValueError("unverified resume")
    result = fit(
        cfg,
        resume=latest if latest.exists() else None,
        stop_after=c.req.limits.max_steps,
        batch_probe=stage == "batch",
        pilot=stage == "pilot",
    )
    if latest.exists():
        c.checkpoint(stage, dict(step=result.get("step"), sha=digest(latest)))
    if (c.path / "best.weights.pt").is_file():
        c.output("vision-model", "best.weights.pt")
    if result["status"] == "stopped" and c.stopping():
        raise InterruptedError
    return result | dict(
        microbatch=config["batch"],
        effective_batch=config["batch"] * config["accumulate"],
        data_workers=config["workers"],
        wait_fraction=result.get("timing", {}).get("io_wait_ratio"),
        step_ms=result.get("timing", {}).get("step_ms"),
    )


def execute(c):
    kind = c.req.job_type
    if c.req.config_id.startswith(("nm-spatial-", "nm-lh-")):
        from .strategy_budget import reserve

        c.strategy_budget = reserve(c)
    if c.options.get("strategy_job") == "stage_archive":
        from planning.spatial.stage_archive import run

        return run(c)
    if c.options.get("strategy_job") == "panel":
        from planning.long_horizon.evaluation import run

        return run(c)
    if c.options.get("strategy_job") == "exact":
        from planning.long_horizon.exact import run

        return run(c)
    if c.options.get("strategy_job") == "baseline":
        from planning.long_horizon.baseline import baseline

        return baseline(c)
    if c.options.get("strategy_job") == "high":
        from planning.spatial.high import run

        return run(c)
    if c.options.get("trace_diagnostics"):
        if c.options.get("browser_diagnostics"):
            from planning.web_audit import run
        else:
            from planning.strategy_audit import run

        return run(c)
    if c.options.get("paired_screen"):
        from .screen import run

        return run(c)
    if c.options.get("supplement"):
        from .supplement import run

        return run(c)
    if c.options.get("motion"):
        from .motion import run

        return run(c)
    if c.options.get("camera"):
        from perception.adapters.web import audit

        return audit(c)
    if kind == "profile_capture":
        from .profiling import trace

        return trace(c)
    if kind == "build":
        return build(c)
    if kind == "test":
        return tests(c)
    if kind == "perception_capture":
        return capture(c)
    if kind == "perception_train":
        return train(c)
    if kind == "perception_eval":
        from .vision import evaluate

        return evaluate(c)
    from planning.jobs import execute as planner

    return planner(c)


def main():
    if os.environ.get("PERCEPTION_WATCHED") != "1" or os.getppid() != int(
        os.environ.get("PERCEPTION_PARENT_PID", "-1")
    ):
        raise RuntimeError("scheduler supervision required")
    c = Context(sys.argv[1])
    signal.signal(signal.SIGTERM, lambda *_: setattr(c, "requested", True))
    try:
        if "study" in c.options:
            from .studies import manifest, report

            manifest(c)
        result = execute(c)
        if "study" in c.options:
            report(c, result, time.monotonic() - c.started)
        record = dict(
            job_id=c.req.job_id,
            config_id=c.req.config_id,
            commit=c.req.git_commit,
            elapsed=time.monotonic() - c.started,
            result=result,
        )
        write_json(c.path / "result.json", record)
        c.output("result", "result.json")
        write_json(c.path / "outputs.json", c.files)
        c.progress("complete", 1, 1, "job", force=True)
        print(encode(record)[:2000], flush=True)
    except InterruptedError:
        print("worker reached a safe boundary", flush=True)
    except BaseException as exc:
        reason = (
            "command_failed"
            if isinstance(exc, subprocess.CalledProcessError)
            else classified_error(exc)
        )
        write_json(
            c.path / "failure.json", dict(reason=reason, type=type(exc).__name__)
        )
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
