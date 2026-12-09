"""One CEC job executor shared by sequential, GPU, SSH and smoke entry points."""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import time
from mlae.attack import AttackRun, ExperimentRunner, RunFailure
from mlae.results import ResultStore, write_manifest
from mlae.benchmarks.cec2027.algorithm_catalog import ALGORITHMS


def write_summary(path, meta, records):
    completed = len({r["sample_id"] for r in records})
    successes = sum(bool(r.get("success")) for r in records)
    requested = meta["samples_requested"]
    write_manifest(path, dict(
        meta, samples_completed=completed, successes=successes,
        success_rate_so_far=successes/completed if completed else 0.,
        success_rate=successes/requested if completed == requested else None,
        status_counts=dict(Counter(r["status"] for r in records)), updated_unix=time.time(),
    ))


def run_job(pool, algorithm_id, indices, max_queries, *, output, run_index=1,
            algorithm_options=None, include_output_metrics=False, on_record=None):
    """Construct the backend/runner once; resume before any model query."""
    if algorithm_id not in ALGORITHMS or ALGORITHMS[algorithm_id] != pool.track:
        raise ValueError(f"algorithm {algorithm_id!r} does not belong to track {pool.track}")
    indices = tuple(indices)
    if len(set(indices)) != len(indices) or not indices or min(indices) < 0 or max(indices) >= len(pool):
        raise ValueError("sample indices must be unique and inside the pool")
    if run_index < 1:
        raise ValueError("run_index must be positive")
    config, backend = pool.attack_config(max_queries=max_queries), pool.backend()
    store = ResultStore(output, include_perturbation=False)
    common = {"algorithm": algorithm_id, "model": pool.model_name, "dataset": pool.dataset_name,
              "track": pool.track, "run_index": run_index, "max_eval": max_queries,
              "samples_requested": len(indices), "epsilon": config.epsilon}
    summary_path = Path(output).with_suffix(".json")

    def requests():
        for index in indices:
            sample = pool.create_sample(index)
            yield AttackRun(sample, config, algorithm_id, backend,
                            2027 + index + 1000003*(run_index-1), 1234 + index,
                            algorithm_options or {})

    def context(run, result):
        index = int(run.sample.sample_id.rsplit("/", 1)[-1])
        data = {k: v for k, v in common.items() if k not in {"samples_requested"}}
        data["sample_index"] = index
        if include_output_metrics and not isinstance(result, RunFailure):
            image = run.sample.image_from_delta(result.perturbation)
            data.update(output_valid=True, pixel_min=float(image.min()), pixel_max=float(image.max()))
        return data

    def completed(run, result):
        write_summary(summary_path, common, store.records())
        if on_record is not None:
            on_record(run, result)

    ExperimentRunner(result_store=store).run(
        requests(), context=context, on_record=completed, retain_results=False)
    records = store.records()
    # Pool implementations may use shorter stable IDs; canonical sample_index is authoritative.
    records = [r for r in records if r["sample_index"] in indices]
    write_summary(summary_path, common, records)
    return records
