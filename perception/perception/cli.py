import argparse
import importlib
import json
import platform
import shutil
from pathlib import Path


def main(argv=None):
    p = argparse.ArgumentParser(prog="perception")
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("doctor")
    mock = sub.add_parser("make-mock")
    mock.add_argument("--windows", type=int, default=1000)
    mock.add_argument("--out", required=True)
    mock.add_argument("--compact", action="store_true")
    gen = sub.add_parser("generate")
    gen.add_argument("--config", default="configs/dataset_synthetic.yaml")
    gen.add_argument("--windows", type=int, default=1000)
    gen.add_argument("--workers", type=int)
    gen.add_argument("--out")
    gen.add_argument("--storage", choices=["npz", "mmap"])
    gen.add_argument("--seed", type=int)
    gen.add_argument("--resume", action="store_true")
    check = sub.add_parser("validate-data")
    check.add_argument("--dataset", required=True)
    tune = sub.add_parser("tune")
    tune.add_argument("run_id")
    tune.add_argument("--config", default="configs/train_mps_safe.yaml")
    tune.add_argument("--seconds", type=int, default=600)
    tune.add_argument("--steps", type=int, default=18)
    tune.add_argument("--max-batch", type=int, choices=[2, 4, 8, 16], default=16)
    tune.add_argument("--max-workers", type=int, choices=[0, 1, 2], default=2)
    train = sub.add_parser("train")
    train.add_argument("--config", required=True)
    train.add_argument("--resume")
    train.add_argument("--output")
    train.add_argument("--stop-after-steps", type=int)
    train.add_argument("--batch-probe", action="store_true")
    train.add_argument("--pilot", action="store_true")
    for name in ("evaluate", "benchmark", "infer"):
        a = sub.add_parser(name)
        a.add_argument("--checkpoint", required=True)
        a.add_argument("--device", choices=["cpu", "mps"], default="cpu")
        if name != "infer":
            a.add_argument("--dataset", required=True)
        if name == "evaluate":
            a.add_argument("--split", choices=["train", "val", "test"], default="test")
            a.add_argument("--config", default="configs/evaluation.yaml")
        elif name == "benchmark":
            a.add_argument("--repeats", type=int, default=30)
            a.add_argument("--live-config")
            a.add_argument(
                "--refine", action=argparse.BooleanOptionalAction, default=None
            )
        else:
            a.add_argument("--frames", nargs="+", required=True)
            a.add_argument("--timestamps", nargs="+", type=float, required=True)
            a.add_argument("--profile-id", required=True)
    job = sub.add_parser("job")
    job.add_argument("operation", choices=["start", "stop", "status", "resume"])
    job.add_argument("run_id")
    job.add_argument("--stage", choices=["batch", "100", "pilot", "train"])
    job.add_argument("--config")
    job.add_argument("--seconds", type=int)
    job.add_argument("--steps", type=int)
    job.add_argument("--acknowledge-stop", action="store_true")
    args = p.parse_args(argv)
    if args.action == "doctor":
        try:
            import torch
        except ModuleNotFoundError as exc:
            if exc.name != "torch":
                raise
            torch = None

        result = dict(
            os=platform.platform(),
            architecture=platform.machine(),
            python=platform.python_version(),
            torch=str(torch.__version__) if torch else None,
            mps_available=torch.backends.mps.is_available() if torch else None,
            mps_built=torch.backends.mps.is_built() if torch else None,
            free_disk=shutil.disk_usage(".").free,
        )
    elif args.action == "validate-data":
        from .data.validate import validate

        result = validate(args.dataset)
    elif args.action in ("make-mock", "generate"):
        from .data.generator import generate

        if args.action == "make-mock":
            from .adapters.synthetic_mock import SyntheticMockProvider
            from .contracts import Profile

            profile = Profile(viewport=(144, 200)) if args.compact else Profile()
            result = generate(SyntheticMockProvider(profile), args.out, args.windows)
        else:
            import yaml

            c = yaml.safe_load(Path(args.config).read_text())
            if c.get("provider") == "merge_sim":
                from .data.parallel import generate_parallel

                for key in ("out", "storage", "seed"):
                    if getattr(args, key) is not None:
                        c[key] = getattr(args, key)
                result = generate_parallel(c, args.windows, args.workers, args.resume)
                print(json.dumps(result, ensure_ascii=False, allow_nan=False))
                return
            if not c.get("provider"):
                p.error(
                    "P1 needs a synthetic rollout provider with atomic RGB + labels; see DATA_FORMAT.md"
                )
            module, name = c["provider"].split(":")
            provider = getattr(importlib.import_module(module), name)()
            if provider.source != "synthetic":
                p.error("generate requires a real synthetic source")
            result = generate(
                provider,
                c["out"],
                args.windows,
                c["frames_per_episode"],
                c["shard_frames"],
            )
        result = {k: v for k, v in result.items() if k != "checksums"}
    elif args.action == "tune":
        from .training.tune import tune

        result = tune(
            args.run_id,
            args.config,
            args.seconds,
            args.steps,
            args.max_batch,
            args.max_workers,
        )
    elif args.action == "train":
        from .training.train import train

        result = train(
            args.config,
            args.resume,
            args.stop_after_steps,
            args.output,
            args.batch_probe,
            args.pilot,
        )
    elif args.action == "job":
        from .training.resource_guard import job

        result = job(
            args.operation,
            args.run_id,
            args.stage,
            args.config,
            seconds=args.seconds,
            steps=args.steps,
            acknowledge=args.acknowledge_stop,
        )
    else:
        from .training.train import configure

        configure(args.device)
        if args.action == "evaluate":
            from .training.evaluate import evaluate_file

            result = evaluate_file(
                args.checkpoint, args.dataset, args.split, args.device, args.config
            )
        elif args.action == "benchmark":
            from .inference.benchmark import benchmark

            if args.repeats < 1:
                p.error("--repeats must be positive")
            result = benchmark(
                args.checkpoint,
                args.dataset,
                args.device,
                args.repeats,
                live_config=args.live_config,
                refine=args.refine,
            )
        else:
            import numpy as np
            from PIL import Image

            from .adapters.external_observation import PublicView
            from .inference.predictor import Predictor
            from .training.checkpoint import inference_model

            if len(args.frames) != len(args.timestamps):
                p.error("one timestamp per frame is required")
            model, profile, state = inference_model(args.checkpoint, args.device)
            base = state["baseline"]
            predict = Predictor(
                model,
                profile,
                base["size"],
                args.device,
                state.get("inference", {}).get("threshold", base["threshold"]),
                base["ui_threshold"],
                **{
                    k: v
                    for k, v in state.get("inference", {}).items()
                    if k
                    in (
                        "calibrated",
                        "refine",
                        "panel",
                        "confidence_map",
                        "source_size",
                    )
                },
            )
            for filename, t in zip(args.frames, args.timestamps):
                with Image.open(filename) as im:
                    result = predict(
                        PublicView(
                            np.array(im.convert("RGB")), t, "cli", args.profile_id
                        )
                    )
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
