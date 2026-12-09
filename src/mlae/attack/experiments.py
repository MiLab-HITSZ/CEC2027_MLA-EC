"""Batch execution shares the single-run path and skips completed requests before querying."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable
from .runner import AttackRun, AttackRunner


@dataclass(frozen=True)
class RunFailure:
    sample_id: str
    algorithm_id: str
    algorithm_seed: int
    problem_seed: int
    error: str


@dataclass(frozen=True)
class ExperimentSummary:
    results: tuple
    failures: tuple
    skipped: int = 0
    completed: int = 0
    success_count: int = 0


class ExperimentRunner:
    def __init__(self, registry=None, result_store=None, capture_first_success=False):
        self._store = result_store
        self._runner = AttackRunner(registry, capture_first_success)

    def run(self, runs: Iterable[AttackRun], *, context=None, on_record=None, retain_results=True):
        results, failures = [], []
        skipped = completed = successes = 0
        for run in runs:
            if self._store is not None:
                self._store.bind(run)
                if self._store.contains(run):
                    skipped += 1
                    continue
            try:
                record = self._runner.run(run)
            except Exception as exc:
                record = RunFailure(run.sample.sample_id, run.algorithm_id,
                                    run.algorithm_seed, run.problem_seed, repr(exc))
            completed += 1
            if isinstance(record, RunFailure):
                failures.append(record)
            else:
                successes += int(record.success)
                if retain_results:
                    results.append(record)
            if self._store is not None:
                self._store.append(record, context(run, record) if context is not None else None, run=run)
            if on_record is not None:
                on_record(run, record)
        return ExperimentSummary(tuple(results), tuple(failures), skipped, completed, successes)
