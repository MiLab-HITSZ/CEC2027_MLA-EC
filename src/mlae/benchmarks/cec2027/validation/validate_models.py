"""Real-checkpoint validation for all 4 x 3 CEC2027 model/dataset pairs.

Checks strict checkpoint loading, raw-pixel input bounds, the exact normalization
observed at the model boundary, output shape, finite values and probability range.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from mlae.benchmarks.cec2027.paths import default_model_validation_report
from mlae.benchmarks.cec2027.pool import CEC2027ProblemSet
from mlae.models.registry import benchmark_profile


CEC2027_PROFILE = benchmark_profile("cec2027")
MODELS = tuple(CEC2027_PROFILE["models"])
DATASETS = tuple(dict.fromkeys(
    dataset
    for model_profile in CEC2027_PROFILE["models"].values()
    for dataset in model_profile["datasets"]
))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalization_target(model_name, network):
    if model_name in ("mlliw", "mlgcn"):
        return network.model
    return network


def _expected_normalized(raw, normalization):
    if normalization in ("imagenet_internal", "imagenet_external"):
        mean = raw.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = raw.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        return (raw - mean) / std
    if normalization == "minus_one_to_one_internal":
        return (raw - 0.5) / 0.5
    if normalization == "raw_0_1":
        return raw
    raise ValueError(f"unknown input normalization policy: {normalization}")


def validate_pair(model_name, dataset_name, device, hash_checkpoint=True):
    started = time.perf_counter()
    pool = CEC2027ProblemSet("1", model_name, dataset_name, device=device)
    model, checkpoint, metadata = pool.model, pool.checkpoint_path, pool.dataset_metadata
    raw_image = torch.from_numpy(pool.load_image(0))
    classes = int(metadata["classes"])
    image_size = int(metadata["image_size"])

    if tuple(raw_image.shape) != (3, image_size, image_size):
        raise ValueError(
            f"raw image shape {tuple(raw_image.shape)} does not match "
            f"(3, {image_size}, {image_size})"
        )
    if not torch.isfinite(raw_image).all():
        raise ValueError("raw image contains NaN or Inf")
    raw_min, raw_max = float(raw_image.min()), float(raw_image.max())
    if raw_min < -1e-6 or raw_max > 1.0 + 1e-6:
        raise ValueError(
            f"raw image must stay in [0,1], got [{raw_min:.6g},{raw_max:.6g}]"
        )
    load_report = metadata.get("checkpoint_load_report") or {}
    if not metadata.get("strict_checkpoint_loading") or not load_report.get("strict"):
        raise RuntimeError("checkpoint was not confirmed as strictly loaded")
    if load_report.get("missing_keys") or load_report.get("unexpected_keys"):
        raise RuntimeError("strict checkpoint load report contains key mismatches")

    external_expected = metadata["input_normalization"] == "imagenet_external"
    if bool(model.normalize_input) != external_expected:
        raise RuntimeError(
            "ProbabilityAdapter external-normalization flag disagrees with registry"
        )

    captured = {}
    network = model.network
    hook_target = _normalization_target(model_name, network)

    def capture_input(_module, inputs):
        if not inputs or not torch.is_tensor(inputs[0]):
            raise TypeError("model boundary did not receive a tensor input")
        captured["input"] = inputs[0].detach().float().cpu()

    hook = hook_target.register_forward_pre_hook(capture_input)
    model.eval()
    batch = raw_image.unsqueeze(0).to(device)
    try:
        with torch.inference_mode():
            output = model(batch)
    finally:
        hook.remove()

    if "input" not in captured:
        raise RuntimeError("normalization boundary hook did not capture model input")
    expected = _expected_normalized(
        raw_image.unsqueeze(0), metadata["input_normalization"]
    )
    observed = captured["input"]
    if observed.shape != expected.shape:
        raise ValueError(
            f"normalized model input shape {tuple(observed.shape)} "
            f"does not match {tuple(expected.shape)}"
        )
    normalization_error = float((observed - expected).abs().max())
    if not torch.allclose(observed, expected, rtol=2e-5, atol=2e-6):
        raise RuntimeError(
            f"normalization mismatch; maximum absolute error={normalization_error:.3e}"
        )

    if isinstance(output, (tuple, list)):
        output = output[0]
    output = output.detach().float()
    if tuple(output.shape) != (1, classes):
        raise ValueError(
            f"probability output shape {tuple(output.shape)} != (1, {classes})"
        )
    if not torch.isfinite(output).all():
        raise ValueError("model output contains NaN or Inf")
    probability_min, probability_max = float(output.min()), float(output.max())
    if probability_min < -1e-6 or probability_max > 1.0 + 1e-6:
        raise ValueError(
            "model output is not a probability tensor: "
            f"[{probability_min:.6g},{probability_max:.6g}]"
        )

    checkpoint_record = {
        **metadata["checkpoint"],
        "sha256": _sha256(checkpoint) if hash_checkpoint else None,
    }
    elapsed = time.perf_counter() - started
    record = {
        "model": model_name,
        "dataset": dataset_name,
        "status": "passed",
        "device": str(device),
        "dataset_split": pool.manifest["split"],
        "dataset_size": len(pool),
        "image_shape": list(raw_image.shape),
        "raw_pixel_range": [raw_min, raw_max],
        "classes": classes,
        "checkpoint": checkpoint_record,
        "strict_checkpoint_loading": True,
        "checkpoint_load_report": load_report,
        "input_normalization": metadata["input_normalization"],
        "external_normalization_applied": bool(model.normalize_input),
        "normalization_max_abs_error": normalization_error,
        "output_shape": list(output.shape),
        "probability_range": [probability_min, probability_max],
        "output_finite": True,
        "elapsed_seconds": round(elapsed, 3),
    }

    del output, batch, model, pool
    gc.collect()
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--output", default=None)
    parser.add_argument("--skip-sha256", action="store_true")
    args = parser.parse_args()

    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    profile = CEC2027_PROFILE
    expected_pairs = [
        (model_name, dataset_name)
        for model_name in args.models
        for dataset_name in args.datasets
        if dataset_name in profile["models"][model_name]["datasets"]
    ]
    records = []
    for model_name, dataset_name in expected_pairs:
        print(f"[START] {model_name}/{dataset_name}", flush=True)
        try:
            record = validate_pair(
                model_name,
                dataset_name,
                args.device,
                hash_checkpoint=not args.skip_sha256,
            )
        except Exception as error:
            record = {
                "model": model_name,
                "dataset": dataset_name,
                "status": "failed",
                "error_type": type(error).__name__,
                "error": str(error),
            }
            gc.collect()
            if torch.cuda.is_available() and str(args.device).startswith("cuda"):
                torch.cuda.empty_cache()
            print(
                f"[FAIL] {model_name}/{dataset_name}: "
                f"{type(error).__name__}: {error}",
                flush=True,
            )
        else:
            print(
                f"[PASS] {model_name}/{dataset_name} "
                f"classes={record['classes']} "
                f"probabilities={record['probability_range']} "
                f"norm_error={record['normalization_max_abs_error']:.2e} "
                f"time={record['elapsed_seconds']:.1f}s",
                flush=True,
            )
        records.append(record)

    passed = sum(record["status"] == "passed" for record in records)
    failed = len(records) - passed
    report = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "project": "MLAE_competition",
        "device": args.device,
        "image_size": int(profile["image_size"]),
        "checks": [
            "real selected checkpoint exists and loads with strict=True",
            "validation image is RGB, correctly resized, finite and in [0,1]",
            "observed model-boundary normalization matches registry policy",
            "output shape equals the dataset class count",
            "output is finite and lies in [0,1]",
        ],
        "summary": {
            "expected_pairs": len(expected_pairs),
            "validated_pairs": len(records),
            "passed": passed,
            "failed": failed,
        },
        "results": records,
    }
    output_path = (
        Path(args.output).expanduser().resolve()
        if args.output
        else default_model_validation_report()
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output_path)
    print(
        f"[SUMMARY] {passed}/{len(records)} passed, {failed} failed; "
        f"report={output_path}",
        flush=True,
    )
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
