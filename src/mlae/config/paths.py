from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


class ResourceConfigurationError(RuntimeError):
    pass


@dataclass(frozen=True)
class ResourcePaths:
    root: Path

    @classmethod
    def from_environment(cls, *, require_exists: bool = True) -> "ResourcePaths":
        raw = os.environ.get("MLAE_RESOURCE_ROOT")
        if not raw:
            raise ResourceConfigurationError("MLAE_RESOURCE_ROOT is required")
        root = Path(raw).expanduser()
        if not root.is_absolute():
            raise ResourceConfigurationError("MLAE_RESOURCE_ROOT must be absolute")
        if require_exists and not root.is_dir():
            raise ResourceConfigurationError(f"resource root does not exist: {root}")
        return cls(root=root.resolve())

    @property
    def datasets(self) -> Path:
        return self.root / "datasets"

    @property
    def checkpoints(self) -> Path:
        return self.root / "checkpoints"

    @property
    def runs(self) -> Path:
        return self.root / "runs"

    @property
    def archive(self) -> Path:
        return self.root / "archive"

    @property
    def cache(self) -> Path:
        return self.root / "cache"

