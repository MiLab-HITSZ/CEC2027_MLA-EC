"""Dataset construction with lazy implementation imports.

The YAML registry is the only maintained source of dataset IDs, aliases,
implementation paths and resource-relative directories.
"""
from __future__ import annotations

import importlib
from pathlib import Path

from mlae.datasets.registry import (
    catalog as dataset_catalog,
    resolve_dataset_name,
)


def dataset_binding(dataset_name: str):
    """Resolve one dataset directly from the canonical registry."""
    canonical = resolve_dataset_name(dataset_name)
    entry = dataset_catalog()[canonical]
    module, name = entry["class_path"].rsplit(":", 1)
    return getattr(importlib.import_module(module), name), entry["relative_root"]


def _default_transform(image_size):
    from torchvision import transforms
    from mlae.datasets.transforms import Warp

    return transforms.Compose([Warp(image_size), transforms.ToTensor()])


def get_transform(dataset_name: str, phase: str, image_size: int):
    """Return the shared resize/to-tensor transform for a registered dataset."""
    resolve_dataset_name(dataset_name)
    return _default_transform(image_size)



def resolve_dataset_root(dataset_name: str, data_root=None) -> Path:
    """Resolve the physical directory for one registered dataset.

    An explicit data_root is the dataset directory itself (the historical
    training-pipeline contract). Without it, use the configured resource root.
    """
    _, relative_root = dataset_binding(dataset_name)
    if data_root is not None:
        return Path(data_root).expanduser().resolve()

    from mlae.config import ResourcePaths

    return (
        ResourcePaths.from_environment().datasets
        / "raw" / "legacy_repo_data" / relative_root
    )


def build_dataset_at(
    dataset_name: str,
    root,
    phase: str,
    image_size: int | None = None,
    transform=None,
    generated_root=None,
):
    """Construct a registered dataset at its already-resolved physical root."""
    dataset_type, _ = dataset_binding(dataset_name)
    if transform is None:
        if image_size is None:
            raise ValueError("image_size is required when no transform is supplied")
        transform = get_transform(dataset_name, phase, image_size)
    options = {
        "root": str(Path(root).expanduser()),
        "transform": transform,
        "phase": phase,
    }
    if generated_root is not None:
        options["generated_root"] = str(Path(generated_root).expanduser())
    return dataset_type(**options)


def build_dataset(
    dataset_name, path_dir, phase, image_size, transform=None, generated_root=None
):
    """Build a dataset beneath a common data directory."""
    _, relative_root = dataset_binding(dataset_name)
    root = Path(path_dir).expanduser() / relative_root
    return build_dataset_at(
        dataset_name,
        root,
        phase,
        image_size=image_size,
        transform=transform,
        generated_root=generated_root,
    )
