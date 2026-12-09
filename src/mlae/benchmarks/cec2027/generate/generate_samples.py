"""Generate the fixed CEC2027 200-image pools for all 12 model/dataset pairs."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime

from mlae.benchmarks.cec2027.paths import pool_directories
from mlae.benchmarks.cec2027.model_loader import build_pair, checkpoint_identity
from mlae.benchmarks.cec2027.config import (
    read_track_config,
    validate_shared_track_configs,
)
from mlae.benchmarks.cec2027.generate.pool import generate_cec2027_pool


def read_track_configs():
    """Load the canonical Track configs and enforce their shared pool contract."""
    validate_shared_track_configs()
    return read_track_config("1"), read_track_config("2")


def pair_seed(base_seed: int, model_name: str, dataset_name: str) -> int:
    digest = hashlib.sha256(
        f"{base_seed}:{model_name}:{dataset_name}".encode("utf-8")
    ).digest()
    return int(base_seed) + int.from_bytes(digest[:4], "big")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="*", help="Optional subset of model names")
    parser.add_argument("--datasets", nargs="*", help="Optional subset of dataset names")
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace only the selected model/dataset output folders")
    parser.add_argument(
        "--backup-existing",
        action="store_true",
        help="Rename selected existing image/target folders before --overwrite",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.batch_size < 1 or args.workers < 0:
        raise SystemExit("--batch-size must be positive and --workers nonnegative")
    if args.backup_existing and not args.overwrite:
        raise SystemExit("--backup-existing requires --overwrite")

    config, _ = read_track_configs()
    models = args.models or config["models"]
    datasets = args.datasets or config["datasets"]
    unknown_models = set(models) - set(config["models"])
    unknown_datasets = set(datasets) - set(config["datasets"])
    if unknown_models or unknown_datasets:
        raise SystemExit(
            f"Unknown model(s) {sorted(unknown_models)} or dataset(s) {sorted(unknown_datasets)}"
        )

    images_root, targets_root = pool_directories(config)
    sample_count = int(config["samples"])
    image_size = int(config["image_size"])
    sample_seed = int(config["sample_seed"])
    target_spec = config["target_spec"]
    for model_name in models:
        for dataset_name in datasets:
            print(
                f"\n[CEC2027] Preparing {model_name}/{dataset_name} "
                f"on {args.device}",
                flush=True,
            )
            dataset = model = None
            try:
                dataset, model, checkpoint, metadata = build_pair(
                    model_name, dataset_name, device=args.device
                )
                current_seed = pair_seed(sample_seed, model_name, dataset_name)
                images_dir = images_root / dataset_name / model_name
                targets_dir = targets_root / dataset_name / model_name
                if args.backup_existing and args.overwrite:
                    backup_tag = datetime.now().strftime("%Y%m%dT%H%M%S")
                    for existing in (images_dir, targets_dir):
                        if existing.exists():
                            backup = existing.with_name(
                                existing.name + ".backup_" + backup_tag
                            )
                            if backup.exists():
                                raise FileExistsError(
                                    "CEC2027 pool backup already exists: " + str(backup)
                                )
                            existing.rename(backup)
                            print(
                                f"[CEC2027] BACKUP {existing} -> {backup}",
                                flush=True,
                            )
                generate_cec2027_pool(
                    model=model,
                    model_name=model_name,
                    dataset_name=dataset_name,
                    dataset=dataset,
                    target_spec=target_spec,
                    images_dir=images_dir,
                    targets_dir=targets_dir,
                    sample_count=sample_count,
                    image_size=image_size,
                    sample_seed=current_seed,
                    batch_size=args.batch_size,
                    workers=args.workers,
                    threshold=float(config["threshold"]),
                    device=args.device,
                    checkpoint_info=checkpoint_identity(checkpoint),
                    overwrite=args.overwrite,
                )
                print(
                    "[CEC2027] MODEL READY "
                    + json.dumps(metadata, ensure_ascii=False),
                    flush=True,
                )
            except Exception as error:
                print(
                    f"[CEC2027] FAILED {model_name}/{dataset_name}: {error!r}",
                    flush=True,
                )
                raise
            finally:
                if model is not None:
                    del model
                if dataset is not None:
                    del dataset
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass

    print(
        "[CEC2027] All requested pools generated: "
        f"{len(models) * len(datasets)} pairs x {sample_count} images",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
