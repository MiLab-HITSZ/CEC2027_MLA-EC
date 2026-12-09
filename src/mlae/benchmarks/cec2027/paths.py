"""Canonical filesystem layout for the CEC2027 benchmark."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_RESOURCE_ROOT = PROJECT_ROOT.with_name(PROJECT_ROOT.name + "_resources")


def resource_root(data_dir: str | Path | None = None) -> Path:
    """Use the explicit data directory, the environment, or the sibling default."""
    raw = data_dir if data_dir is not None else os.environ.get("MLAE_RESOURCE_ROOT")
    root = Path(raw).expanduser() if raw else DEFAULT_RESOURCE_ROOT
    if not root.is_absolute():
        raise ValueError("data_dir must be an absolute path")
    return root


def competition_root() -> Path:
    """Return the CEC2027 resource root, honoring an explicit override."""
    raw = os.environ.get("MLAE_CEC2027_ROOT")
    root = Path(raw).expanduser() if raw else resource_root() / "competition" / "2027"
    if not root.is_absolute():
        raise ValueError("MLAE_CEC2027_ROOT must be an absolute path")
    return root


def resolve_resource_path(value: str | Path, data_dir: str | Path | None = None) -> Path:
    """Resolve an absolute path as-is or a relative path beneath resource_root."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else resource_root(data_dir) / path


def pool_directories(
    config: Mapping[str, object],
    competition_root_override: str | Path | None = None,
    *,
    data_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    """Resolve image/target pool directories from config or a root override."""
    override = competition_root_override
    if override is not None:
        root = Path(override).expanduser()
        if not root.is_absolute():
            raise ValueError("competition_root_override must be an absolute path")
        return root / "images", root / "targets"

    if data_dir is None and os.environ.get("MLAE_CEC2027_ROOT"):
        root = competition_root()
        return root / "images", root / "targets"

    try:
        images = config["images_root"]
        targets = config["targets_root"]
    except KeyError as error:
        raise ValueError(f"CEC2027 Track config is missing {error.args[0]!r}") from error
    return resolve_resource_path(str(images), data_dir), resolve_resource_path(str(targets), data_dir)


def output_directory(name: str) -> Path:
    """Return a named CEC2027 output directory under the external resource root."""
    if not name or Path(name).name != name:
        raise ValueError("output directory name must be a single non-empty path component")
    return competition_root() / "test" / name


def default_smoke_report_path(hostname: str, device: str) -> Path:
    device_tag = str(device).replace(":", "_").replace("/", "_")
    return competition_root() / "test" / f"algorithm_smoke_{hostname}_{device_tag}.json"


def default_model_validation_report() -> Path:
    return competition_root() / "test" / "model_matrix_validation.json"


def default_pipeline_validation_report() -> Path:
    return competition_root() / "test" / "validation_report.json"
