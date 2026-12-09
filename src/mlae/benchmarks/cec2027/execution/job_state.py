"""Shared CEC2027 job identity, completion checks, and in-memory lifecycle state.

Schedulers retain their own resource orchestration (local GPUs vs. remote SSH
workers); this module owns only the task matrix and state transitions common
to both schedulers. Durable progress remains in each worker's JSONL/summary.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from mlae.benchmarks.cec2027.algorithm_catalog import ALGORITHMS
from mlae.benchmarks.cec2027.paths import output_directory
from mlae.benchmarks.cec2027.config import read_track_config

JobKey = tuple[str, str, str, str, int]
DEFAULT_OUTPUT = output_directory("algorithms_total")


class JobStatus(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETE = "COMPLETE"
    FAILED = "FAILED"


@dataclass
class JobRecord:
    key: JobKey
    status: JobStatus = JobStatus.PENDING
    attempts: int = 0
    worker: str | None = None
    error: str | None = None


class JobLedger:
    """Track scheduler-local job states with explicit, validated transitions."""

    def __init__(self, jobs: list[JobKey]):
        self._order = list(jobs)
        if len(set(self._order)) != len(self._order):
            raise ValueError("job list contains duplicate job keys")
        self._records = {job: JobRecord(job) for job in self._order}
        self._pending_order = list(self._order)

    def pending_jobs(self) -> list[JobKey]:
        # Retries are appended to the tail, matching the original multi-host FIFO.
        return list(self._pending_order)

    def failed_jobs(self) -> list[JobKey]:
        return [
            job for job in self._order
            if self._records[job].status is JobStatus.FAILED
        ]

    def status_of(self, job: JobKey) -> JobStatus:
        return self._records[job].status

    def attempts_of(self, job: JobKey) -> int:
        return self._records[job].attempts

    def start(self, job: JobKey, worker: str) -> None:
        record = self._records[job]
        if record.status is not JobStatus.PENDING:
            raise RuntimeError(
                f"cannot start {job}: current state is {record.status.value}"
            )
        self._pending_order.remove(job)
        record.status = JobStatus.RUNNING
        record.attempts += 1
        record.worker = worker
        record.error = None

    def finish(
        self,
        job: JobKey,
        *,
        success: bool,
        error: str | None = None,
        max_retries: int = 0,
    ) -> JobStatus:
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        record = self._records[job]
        if record.status is not JobStatus.RUNNING:
            raise RuntimeError(
                f"cannot finish {job}: current state is {record.status.value}"
            )

        record.worker = None
        if success:
            record.status = JobStatus.COMPLETE
            record.error = None
        else:
            record.error = error or "job failed"
            if record.attempts <= max_retries:
                record.status = JobStatus.PENDING
                self._pending_order.append(job)
            else:
                record.status = JobStatus.FAILED
        return record.status

    def status_counts(self) -> dict[str, int]:
        return {
            status.value: sum(
                record.status is status for record in self._records.values()
            )
            for status in JobStatus
        }


def job_stem(track: str, algorithm: str, model: str, dataset: str, repeat: int) -> str:
    """Stable output stem shared by local and remote workers."""
    return f"track{track}_{algorithm}_{model}_{dataset}_run{repeat}"


def build_jobs(args) -> list[JobKey]:
    """Build the ordered benchmark matrix from the canonical track configs."""
    jobs = []
    for name in args.algorithms:
        track = ALGORITHMS[name]
        config = read_track_config(track)
        models = args.models or config["models"]
        datasets = args.datasets or config["datasets"]
        for model in models:
            if model not in config["models"]:
                raise ValueError(f"unknown model {model} for track {track}")
            for dataset in datasets:
                if dataset not in config["datasets"]:
                    raise ValueError(f"unknown dataset {dataset} for track {track}")
                for repeat in range(1, args.repeats + 1):
                    jobs.append((track, name, model, dataset, repeat))
    if len(set(jobs)) != len(jobs):
        raise ValueError("job matrix contains duplicate jobs")
    return jobs


def is_job_complete(
    job: JobKey,
    output: Path,
    samples: int,
    max_eval: int,
) -> bool:
    """Check the same completion contract before either scheduler launches work."""
    summary_path = output / (job_stem(*job) + ".json")
    if not summary_path.exists():
        return False
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (
        summary.get("track") == job[0]
        and summary.get("algorithm") == job[1]
        and summary.get("model") == job[2]
        and summary.get("dataset") == job[3]
        and summary.get("samples_completed", 0) >= samples
        and summary.get("max_eval") == max_eval
        and summary.get("run_index") == job[4]
    )
