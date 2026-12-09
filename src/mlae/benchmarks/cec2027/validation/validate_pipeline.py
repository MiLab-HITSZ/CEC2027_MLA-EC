"""End-to-end CEC2027 pool, model-accuracy and public-problem API checks."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from dataclasses import replace
from mlae.attack.runner import _build_problem
from mlae.attack import ScoreFeedback

from mlae.benchmarks.cec2027.paths import default_pipeline_validation_report
from mlae.benchmarks.cec2027.pool import CEC2027ProblemSet
from mlae.benchmarks.cec2027.config import (
    read_track_config,
    validate_shared_track_configs,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="*")
    parser.add_argument("--datasets", nargs="*")
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--report",
        type=Path,
        default=Path(
            os.environ.get(
                "MLAE_CEC2027_TEST_REPORT",
                str(default_pipeline_validation_report()),
            )
        ),
    )
    return parser.parse_args()


def validate_track_problem(problem_set: CEC2027ProblemSet, batch_size: int) -> dict:
    """Validate saved clean images through the same typed Oracle as attacks."""
    config = replace(problem_set.attack_config(), max_queries=max(len(problem_set), 1))
    problem, service = _build_problem(
        problem_set.create_sample(0), config, problem_set.backend(), np.random.default_rng(1234))
    predictions = []
    sample_count = len(problem_set)
    threshold = float(problem_set.config["threshold"])

    for start in range(0, sample_count, batch_size):
        indices = list(range(start, min(start + batch_size, sample_count)))
        images = problem_set.load_images(indices)
        feedback = problem.oracle.query(images)
        output = feedback.scores if isinstance(feedback, ScoreFeedback) else feedback.labels

        expected_shape = (len(indices), problem_set.original_labels.shape[1])
        if output.shape != expected_shape:
            raise AssertionError(
                f"{problem_set.model_name}/{problem_set.dataset_name}/track "
                f"{problem_set.track}: query output {output.shape}, expected {expected_shape}"
            )
        if not np.isfinite(output).all():
            raise AssertionError("Problem query returned NaN or Inf")

        if problem_set.config["access"] == "score_based":
            if output.min() < -1e-6 or output.max() > 1.0 + 1e-6:
                raise AssertionError("Score-based track did not return probabilities")
            predicted = (output >= threshold).astype(np.int8)
        else:
            if not np.isin(output, [0, 1]).all():
                raise AssertionError("Label-only track leaked scores instead of binary labels")
            predicted = output.astype(np.int8)

        truth = problem_set.original_labels[indices]
        if not np.array_equal(predicted, truth):
            mismatches = np.flatnonzero(np.any(predicted != truth, axis=1))
            raise AssertionError(
                f"Clean accuracy is not 100%: {len(mismatches)}/{len(indices)} "
                f"mismatched in batch beginning at {start}"
            )
        predictions.extend(predicted.tolist())

    if problem.oracle.evaluations != sample_count:
        raise AssertionError(
            f"Query accounting mismatch: {problem.oracle.evaluations} != {sample_count}"
        )

    if problem_set.config["access"] == "decision_based" and hasattr(problem, "query_scores"):
        raise AssertionError("Decision-based problem exposed raw scores")

    return {
        "track": problem_set.track,
        "access": problem_set.config["access"],
        "problem_type": type(problem).__name__,
        "samples": sample_count,
        "clean_correct": len(predictions),
        "clean_accuracy": 1.0,
        "query_calls": problem.oracle.evaluations,
        "class_count": int(problem_set.original_labels.shape[1]),
        "image_shape": list(problem.sample.image.shape),
        "problem_factory": "_build_problem",
        "query_api": "PASS",
    }


def validate_pair(model_name: str, dataset_name: str, device: str, batch_size: int) -> dict:
    score_set = CEC2027ProblemSet("1", model_name, dataset_name, device=device)
    metadata = score_set.dataset_metadata
    if not metadata.get("strict_checkpoint_loading"):
        raise AssertionError(
            f"{model_name}/{dataset_name} checkpoint was not strictly loaded"
        )
    if metadata.get("output_mode") not in {"logits", "probabilities"}:
        raise AssertionError(
            f"{model_name}/{dataset_name} has no valid native output contract"
        )
    label_set = CEC2027ProblemSet(
        "2", model_name, dataset_name, model=score_set.model, device=device
    )

    # The two tracks must use exactly the same sample IDs and target vectors.
    for field in ("original_labels", "target_labels", "target_mask", "source_indices"):
        if not np.array_equal(getattr(score_set, field), getattr(label_set, field)):
            raise AssertionError(f"Track 1 and Track 2 differ in {field}")

    score_result = validate_track_problem(score_set, batch_size)
    label_result = validate_track_problem(label_set, batch_size)
    result = {
        "model": model_name,
        "dataset": dataset_name,
        "checkpoint": metadata["checkpoint"],
        "strict_checkpoint_loading": metadata["strict_checkpoint_loading"],
        "checkpoint_load_report": metadata["checkpoint_load_report"],
        "native_output_mode": metadata["output_mode"],
        "input_normalization": metadata["input_normalization"],
        "external_normalization_applied": metadata[
            "external_normalization_applied"
        ],
        "classes": metadata["classes"],
        "samples": len(score_set),
        "target_rule": "hide_1_add_1_preserve_others",
        "track_1": score_result,
        "track_2": label_result,
        "status": "PASS",
    }
    print(
        f"[CEC2027 TEST] PASS {model_name}/{dataset_name}: "
        f"Track1 {score_result['clean_correct']}/{score_result['samples']} "
        f"Track2 {label_result['clean_correct']}/{label_result['samples']}",
        flush=True,
    )
    del score_set, label_set
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    return result


def main():
    args = parse_args()
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be positive")

    validate_shared_track_configs()
    config = read_track_config("1")
    models = args.models or config["models"]
    datasets = args.datasets or config["datasets"]
    if set(models) - set(config["models"]):
        raise SystemExit(f"Unknown model(s): {sorted(set(models) - set(config['models']))}")
    if set(datasets) - set(config["datasets"]):
        raise SystemExit(f"Unknown dataset(s): {sorted(set(datasets) - set(config['datasets']))}")

    results = []
    for model_name in models:
        for dataset_name in datasets:
            results.append(
                validate_pair(model_name, dataset_name, args.device, args.batch_size)
            )

    args.report.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "PASS",
        "pairs": len(results),
        "tracks": 2,
        "samples_per_pair_per_track": int(config["samples"]),
        "total_clean_predictions": (
            len(results) * 2 * int(config["samples"])
        ),
        "expected_clean_accuracy": 1.0,
        "strict_checkpoint_loading": "PASS",
        "input_normalization": "PASS",
        "probability_output_contract": "PASS",
        "problem_query_api": "PASS",
        "results": results,
    }
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"[CEC2027 TEST] ALL PASS: {len(results)} pairs, "
        f"{len(results) * 2} track pools, "
        f"{len(results) * 2 * int(config['samples'])} clean predictions; "
        f"report={args.report}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
