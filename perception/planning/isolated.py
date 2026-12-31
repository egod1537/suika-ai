"""Evaluator-side RGB transport; no file paths or simulation state in the frame protocol."""

import contextlib
import json
import mmap
import os
import select
import struct
import subprocess
import sys
import sysconfig
import tempfile
import time
import zipfile

import numpy as np

from experiment_runtime.paths import PROJECT
from perception.data.schemas import digest, write_json

SOURCES = (
    "planning/__init__",
    "planning/proposal",
    "planning/policy",
    "planning/public_state",
    "planning/contours",
    "planning/token_features",
    "planning/set_network",
    "perception/__init__",
    "perception/contracts",
    "perception/adapters/__init__",
    "perception/adapters/display",
    "perception/adapters/policy_state",
    "perception/adapters/external_observation",
    "perception/data/__init__",
    "perception/data/regions",
    "perception/data/transforms",
    "perception/inference/__init__",
    "perception/inference/predictor",
    "perception/inference/stream",
    "perception/inference/panel",
    "perception/inference/web_panel",
    "perception/inference/web_score",
    "perception/inference/refine",
    "perception/models/__init__",
    "perception/models/model",
    "perception/models/backbone",
    "perception/models/dense_heads",
    "perception/models/temporal",
    "perception/models/ui_heads",
    "perception/models/decoder",
    "perception/models/tracker",
)


def archive(path):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for module in (*SOURCES, "planning/rgb_worker"):
            name = "__main__" if module == "planning/rgb_worker" else module
            header = zipfile.ZipInfo(name + ".py")
            header.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(header, (PROJECT / (module + ".py")).read_bytes())
    return digest(path)


def camera_heartbeat(pid, device_pid, memory, now, samples, elapsed):
    """The exact trainer wire format consumed by the independent MPS watchdog."""
    keys = {
        "current_allocated_memory",
        "driver_allocated_memory",
        "recommended_max_memory",
    }
    if (
        set(memory) != keys
        or any(type(v) is not int or v < 0 for v in memory.values())
        or memory["recommended_max_memory"] == 0
    ):
        raise ValueError("missing device telemetry")
    return dict(
        pid=pid,
        device_pid=device_pid,
        phase="rgb",
        at=now,
        step=samples,
        epoch=0,
        samples_s=samples / max(1.0e-6, elapsed),
        queue_depth=0,
        eta=None,
        **memory,
    )


class CameraClient:
    def __init__(self, c, proc, region):
        self.c = c
        self.proc = proc
        self.pixels = np.ndarray((4, 1080, 1920, 3), np.uint8, buffer=region)
        self.last = 0.0
        self.started = time.monotonic()
        self.samples = 0
        self.header = self.receive()
        if self.header.get("ready") is not True or not self.header.get("unavailable"):
            raise RuntimeError("unverified actor process")

    def receive(self):
        if not select.select([self.proc.stdout], [], [], 35)[0]:
            raise TimeoutError("RGB worker unresponsive")
        data = self.proc.stdout.readline(16384)
        if not data or not data.endswith(b"\n"):
            raise RuntimeError("inference worker closed unexpectedly")
        event = json.loads(data)
        now = time.time()
        self.samples += int("proposal" in event)
        # Relay the isolated worker's measured MPS counters to the existing owner
        # heartbeat. The watchdog also measures the entire process tree.
        if self.c.req.resources.gpu_slots and now - self.last >= 1:
            payload = camera_heartbeat(
                os.getpid(),
                self.proc.pid,
                event["memory"],
                now,
                self.samples,
                time.monotonic() - self.started,
            )
            write_json(self.c.path / "trainer.json", payload)
            self.last = now
        return event

    def predict(self, frames, display=None):
        t = time.perf_counter()
        stamps = []
        for i, (stamp, state) in enumerate(frames):
            rgb = (
                state if display is None else display.render(state, visibility=False)[0]
            )
            if rgb.shape != self.pixels.shape[1:] or rgb.dtype != np.uint8:
                raise ValueError("invalid RGB array")
            if not np.shares_memory(rgb, self.pixels[i]):
                self.pixels[i] = rgb
            stamps.append(stamp)
        a = time.perf_counter()
        self.proc.stdin.write(struct.pack("!4d", *stamps))
        self.proc.stdin.flush()
        event = self.receive()
        duration = time.perf_counter() - a
        info = event["timing"]
        info.update(
            capture_ms=1000 * (a - t),
            ipc_ms=max(0, 1000 * duration - info["total_ms"]),
            end_to_end_ms=1000 * (time.perf_counter() - t),
        )
        return event


@contextlib.contextmanager
def camera(c, bundle, device):
    work = c.path / "camera"
    work.mkdir(mode=0o700, exist_ok=True)
    entry = work / "policy.pyz"
    sha = archive(entry)
    env = {
        k: os.environ[k]
        for k in ("PATH", "TMPDIR", "LANG", "LC_ALL")
        if k in os.environ
    }
    env.update(
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        PYTORCH_ENABLE_MPS_FALLBACK="0",
    )
    with tempfile.TemporaryFile(dir=work) as rgb, bundle.open("rb") as weights:
        nbytes = 4 * 1920 * 1080 * 3
        rgb.truncate(nbytes)
        with mmap.mmap(rgb.fileno(), nbytes, access=mmap.ACCESS_WRITE) as region:
            # pass_fds closes all unrelated handles, including all GT data files.
            args = [
                sys.executable,
                "-I",
                "-B",
                "-S",
                str(entry),
                sysconfig.get_path("purelib"),
                str(weights.fileno()),
                digest(bundle),
                device,
                str(rgb.fileno()),
            ]
            with subprocess.Popen(
                args,
                cwd=work,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                pass_fds=(weights.fileno(), rgb.fileno()),
            ) as proc:
                try:
                    session = CameraClient(c, proc, region)
                    session.header.update(
                        inference_sha256=sha, bundle_sha256=digest(bundle)
                    )
                    write_json(c.path / "isolation.json", session.header)
                    yield session
                finally:
                    proc.stdin.close()
                    try:
                        proc.wait(timeout=6)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                if proc.returncode:
                    raise RuntimeError("isolated inference failed verification")
