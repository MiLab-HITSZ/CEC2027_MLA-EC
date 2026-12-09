"""CEC2027 fixed image/target pool export implementation."""
from __future__ import annotations

import torch


def generate_cec2027_pool(
    model,
    model_name,
    dataset_name,
    dataset,
    target_spec,
    images_dir,
    targets_dir,
    sample_count=200,
    image_size=448,
    sample_seed=2027,
    batch_size=8,
    workers=4,
    threshold=0.5,
    device="cpu",
    checkpoint_info=None,
    overwrite=False,
):
    """Export a deterministic pool of correctly classified CEC2027 images.

    The model passed here must return probabilities for raw RGB tensors in
    [0, 1]. Sampling is without replacement using reservoir sampling, so the
    selected images are random among all eligible validation examples without
    keeping the full validation set in memory.
    """
    import json
    import random as random_module
    import shutil
    from pathlib import Path

    import numpy as np
    from PIL import Image
    from torch.utils.data import DataLoader
    from tqdm import tqdm

    from mlae.attack.targets import TargetSpec

    if sample_count < 1 or batch_size < 1 or workers < 0:
        raise ValueError("sample_count/batch_size must be positive and workers nonnegative")
    if image_size < 1 or not 0.0 < threshold < 1.0:
        raise ValueError("invalid image_size or threshold")

    spec = TargetSpec.from_config(target_spec)
    if spec.mode != "random_counts":
        raise ValueError("CEC2027 target_spec must use random hide/add counts")
    if spec.hide_count != 1 or spec.add_count != 1 or not spec.preserve_others:
        raise ValueError("CEC2027 requires exactly one hidden positive and one added negative")

    images_dir = Path(images_dir)
    targets_dir = Path(targets_dir)
    manifest_path = targets_dir / "manifest.json"
    expected_checkpoint = checkpoint_info or {}
    if images_dir.exists() or targets_dir.exists():
        if not overwrite and manifest_path.is_file():
            try:
                existing = json.loads(manifest_path.read_text(encoding="utf-8"))
                image_files = list(images_dir.glob("*.png"))
                reusable = (
                    existing.get("model") == model_name
                    and existing.get("dataset") == dataset_name
                    and existing.get("sample_count") == sample_count
                    and existing.get("image_size") == image_size
                    and existing.get("target_spec") == target_spec
                    and existing.get("sample_seed") == sample_seed
                    and existing.get("checkpoint") == expected_checkpoint
                    and existing.get("correct_predictions") == sample_count
                    and len(image_files) == sample_count
                    and all((targets_dir / name).is_file() for name in (
                        "original_labels.npy", "target_labels.npy",
                        "target_mask.npy", "source_indices.npy", "samples.json",
                    ))
                )
                if reusable:
                    print("[CEC2027] REUSE {}/{}: {}/{} correct".format(
                        model_name, dataset_name, sample_count, sample_count
                    ), flush=True)
                    return existing
            except (OSError, ValueError, TypeError):
                pass
            raise FileExistsError(
                "Output already exists or is incomplete. Use --overwrite to rebuild: "
                + str(images_dir) + " ; " + str(targets_dir)
            )
        if not overwrite:
            raise FileExistsError(
                "Output already exists without a complete manifest. Use --overwrite: "
                + str(images_dir) + " ; " + str(targets_dir)
            )
        if images_dir.exists():
            shutil.rmtree(images_dir)
        if targets_dir.exists():
            shutil.rmtree(targets_dir)

    def collate(items):
        image_batch = torch.stack([item[0][0] for item in items])
        label_batch = torch.stack([
            item[1] if torch.is_tensor(item[1]) else torch.as_tensor(item[1])
            for item in items
        ])
        names = [str(item[0][1]) for item in items]
        return image_batch, label_batch, names

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=str(device).startswith("cuda"),
        collate_fn=collate,
    )
    model = model.to(device).eval()
    rng = random_module.Random(int(sample_seed))
    reservoir = []
    eligible_count = 0
    processed = 0
    class_count = int(dataset.get_number_classes())

    with torch.inference_mode():
        for images, labels, names in tqdm(loader, desc=f"CEC2027 {model_name}/{dataset_name}"):
            probabilities = model(images.to(device, non_blocking=True))
            if isinstance(probabilities, (tuple, list)):
                probabilities = probabilities[0]
            probabilities = probabilities.detach().float().cpu().numpy()
            if probabilities.shape != (len(images), class_count):
                raise ValueError(
                    f"{model_name}/{dataset_name}: model output {probabilities.shape}, "
                    f"expected {(len(images), class_count)}"
                )
            if not np.isfinite(probabilities).all():
                raise ValueError(f"{model_name}/{dataset_name}: non-finite model scores")

            original = (labels.detach().cpu().numpy() > 0).astype(np.int8)
            predicted = (probabilities >= threshold).astype(np.int8)
            positive_count = original.sum(axis=1)
            feasible = (
                (positive_count >= spec.hide_count)
                & ((class_count - positive_count) >= spec.add_count)
            )
            eligible_rows = np.flatnonzero(
                np.all(predicted == original, axis=1) & feasible
            )

            image_array = images.detach().cpu().numpy()
            for local_index in eligible_rows.tolist():
                eligible_count += 1
                image_u8 = np.clip(
                    np.rint(image_array[local_index].transpose(1, 2, 0) * 255.0),
                    0, 255,
                ).astype(np.uint8)
                record = {
                    "source_index": processed + local_index,
                    "source_name": names[local_index],
                    "image": image_u8,
                    "original": original[local_index].copy(),
                }
                if len(reservoir) < sample_count:
                    reservoir.append(record)
                else:
                    replacement = rng.randrange(eligible_count)
                    if replacement < sample_count:
                        reservoir[replacement] = record
            processed += len(images)

    if len(reservoir) != sample_count:
        raise RuntimeError(
            f"{model_name}/{dataset_name}: only {eligible_count} clean-correct and "
            f"target-feasible validation images; {sample_count} required"
        )

    reservoir.sort(key=lambda row: row["source_index"])
    original_labels = np.stack([row["original"] for row in reservoir]).astype(np.int8)
    target_labels, target_mask = spec.generate(
        original_labels, rng=random_module.Random(spec.seed)
    )
    target_labels = np.asarray(target_labels, dtype=np.int8)
    target_mask = np.asarray(target_mask, dtype=bool)

    hidden_counts = ((original_labels == 1) & (target_labels == 0)).sum(axis=1)
    added_counts = ((original_labels == 0) & (target_labels == 1)).sum(axis=1)
    if not np.all(hidden_counts == spec.hide_count):
        raise RuntimeError("Target generation did not hide exactly one positive label")
    if not np.all(added_counts == spec.add_count):
        raise RuntimeError("Target generation did not add exactly one negative label")
    if spec.preserve_others and not target_mask.all():
        raise RuntimeError("preserve_others=True must produce an all-label target mask")

    images_dir.mkdir(parents=True, exist_ok=True)
    targets_dir.mkdir(parents=True, exist_ok=True)
    sample_records = []
    for index, row in enumerate(reservoir):
        filename = "{:04d}.png".format(index)
        Image.fromarray(row["image"], mode="RGB").save(images_dir / filename, format="PNG")
        hidden = np.flatnonzero(
            (original_labels[index] == 1) & (target_labels[index] == 0)
        ).astype(int).tolist()
        added = np.flatnonzero(
            (original_labels[index] == 0) & (target_labels[index] == 1)
        ).astype(int).tolist()
        sample_records.append({
            "sample_index": index,
            "source_index": int(row["source_index"]),
            "source_name": row["source_name"],
            "image_file": filename,
            "hidden_positive_labels": hidden,
            "added_negative_labels": added,
        })

    np.save(targets_dir / "original_labels.npy", original_labels)
    np.save(targets_dir / "target_labels.npy", target_labels)
    np.save(targets_dir / "target_mask.npy", target_mask)
    np.save(
        targets_dir / "source_indices.npy",
        np.asarray([row["source_index"] for row in reservoir], dtype=np.int64),
    )
    (targets_dir / "samples.json").write_text(
        json.dumps(sample_records, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    manifest = {
        "format": "cec2027-image-target-pool-v1",
        "model": model_name,
        "dataset": dataset_name,
        "split": "val",
        "sample_count": sample_count,
        "correct_predictions": sample_count,
        "accuracy_on_selected": 1.0,
        "eligible_count": eligible_count,
        "source_validation_size": len(dataset),
        "image_size": image_size,
        "class_count": class_count,
        "threshold": threshold,
        "target_type": "random",
        "target_spec": target_spec,
        "sample_seed": int(sample_seed),
        "checkpoint": expected_checkpoint,
        "images_dir": str(images_dir),
        "targets_dir": str(targets_dir),
    }
    temporary_manifest = manifest_path.with_suffix(".json.tmp")
    temporary_manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary_manifest.replace(manifest_path)
    print(
        "[CEC2027] GENERATED {}/{}: {}/{} clean-correct samples; "
        "hide=1/add=1".format(
            model_name, dataset_name, sample_count, sample_count
        ),
        flush=True,
    )
    return manifest
