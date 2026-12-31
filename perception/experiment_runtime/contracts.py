"""The only shared wire contract, for CLI, scheduling, planner and dashboard."""

import hashlib
import json
import math
import re
from datetime import UTC, datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

ID = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")]
Digest = Annotated[str, StringConstraints(pattern="^[0-9a-f]{64}$")]
Revision = Annotated[str, StringConstraints(pattern="^[0-9a-f]{40}$")]
JobType = Literal[
    "build",
    "test",
    "perception_capture",
    "perception_train",
    "perception_eval",
    "mcts_benchmark",
    "mcts_rollout",
    "policy_train",
    "policy_eval",
    "expert_iteration",
    "rl_train",
    "rl_eval",
    "imitation_train",
    "policy_export",
    "policy_closed_loop_eval",
    "profile_capture",
]
State = Literal[
    "queued",
    "preflight",
    "running",
    "pausing",
    "paused",
    "stopping",
    "stopped",
    "succeeded",
    "failed",
    "blocked",
]
Pressure = Literal["normal", "warning", "critical", "unknown"]
ACTIVE = ("preflight", "running", "pausing", "stopping")
MOVES = {
    "queued": {"preflight", "stopped", "blocked"},
    "preflight": {"running", "stopping", "blocked", "failed"},
    "running": {"pausing", "stopping", "succeeded", "blocked", "failed", "paused"},
    "pausing": {"paused", "stopping", "succeeded", "failed", "blocked"},
    "stopping": {"stopped", "failed", "blocked", "succeeded"},
    "paused": {"queued", "stopped"},
    "blocked": {"queued", "stopped"},
    "failed": {"queued"},
    "stopped": {"queued"},
    "succeeded": set(),
}
GIB = 1 << 30
MIB = 1 << 20


def utc():
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def encode(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))


def digest_obj(obj):
    return hashlib.sha256(encode(obj).encode()).hexdigest()


class Contract(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, frozen=True, allow_inf_nan=False
    )


class Resources(Contract):
    cpu_workers: int = Field(ge=1, le=8)
    cpu_threads_per_worker: int = Field(ge=1, le=3)
    gpu_slots: Literal[0, 1]
    estimated_rss_bytes: int = Field(gt=0, le=8 * GIB)
    estimated_driver_bytes: int = Field(ge=0, le=6 * GIB)
    estimated_disk_bytes: int = Field(gt=0, le=16 * GIB)
    queue_limit: int = Field(ge=1, le=64)

    @model_validator(mode="after")
    def budget(self):
        if self.cpu_workers * self.cpu_threads_per_worker > 8 or bool(
            self.estimated_driver_bytes
        ) != bool(self.gpu_slots):
            raise ValueError("resource combination")
        return self


class Limits(Contract):
    max_wall_seconds: int = Field(ge=1, le=3600)
    max_steps: int | None = Field(default=None, ge=1, le=1000000)
    max_episodes: int | None = Field(default=None, ge=1, le=10000)
    max_epochs: int | None = Field(default=None, ge=1, le=30)
    safety_profile_id: Literal["mac-safe-v1"] = "mac-safe-v1"


class Selection(Contract):
    config_id: ID
    job_type: JobType | None = None
    idempotency_key: ID
    seed: int | None = Field(default=None, ge=0, le=2147483647)
    depends_on: list[ID] = Field(default_factory=list, max_length=8)
    dataset_id: ID | None = None
    checkpoint_id: ID | None = None
    limits: Limits | None = None

    @model_validator(mode="after")
    def unique(self):
        if len(set(self.depends_on)) != len(self.depends_on):
            raise ValueError("duplicate dependency")
        return self


class Request(Selection):
    schema_version: Literal[1] = 1
    job_id: ID
    job_type: JobType
    created_at_utc: str
    config_hash: Digest
    git_commit: Revision
    profile_id: ID
    dataset_hash: Digest | None
    seed: int = Field(ge=0, le=2147483647)
    resources: Resources
    limits: Limits
    requested_by: ID


class Progress(Contract):
    done: int = Field(ge=0)
    total: int = Field(ge=0)
    unit: ID

    @model_validator(mode="after")
    def check(self):
        if self.done > self.total:
            raise ValueError("work exceeds plan")
        return self


class Status(Contract):
    job_id: ID
    state: State
    stage: ID
    progress: Progress
    metrics_seq: int
    pid: int | None
    start_time: float | None
    last_heartbeat_utc: str | None
    reason_code: str | None
    checkpoint_id: ID | None
    log_cursor: int


class Metric(Contract):
    value: float | int | bool | str | None
    unit: str = Field(min_length=1, max_length=36)
    available: bool
    reason: str | None = Field(default=None, max_length=100)

    @model_validator(mode="after")
    def validate_data(self):
        if self.available != (self.value is not None) or (
            not self.available and not self.reason
        ):
            raise ValueError("unavailable metrics need a reason and a null value")
        if isinstance(self.value, str) and len(self.value) > 128:
            raise ValueError("long metric")
        return self


class Event(Contract):
    schema_version: Literal[1] = 1
    event_id: int = Field(ge=1)
    timestamp_utc: str
    monotonic_ns: int = Field(ge=0)
    job_id: ID | None = None
    run_id: ID | None = None
    source: ID
    stage: ID
    kind: Literal[
        "heartbeat", "resource", "progress", "metric", "log", "checkpoint", "transition"
    ]
    metrics: dict[ID, Metric] = Field(max_length=128)

    @model_validator(mode="after")
    def check_utc(self):
        if (
            not self.timestamp_utc.endswith("Z")
            or not datetime.fromisoformat(self.timestamp_utc).tzinfo
        ):
            raise ValueError("UTC required")
        if "pressure" in self.metrics and self.metrics["pressure"].value not in (
            "normal",
            "warning",
            "critical",
            "unknown",
        ):
            raise ValueError("invalid pressure")
        return self


def metric(value, unit="count", reason="not reported"):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("non-finite metric")
    return Metric(
        value=value,
        unit=unit,
        available=value is not None,
        reason=None if value is not None else reason,
    ).model_dump(exclude_none=False)


def safe_id(key):
    if not isinstance(key, str) or not re.fullmatch(
        r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", key
    ):
        raise ValueError("invalid identifier")
    return key
