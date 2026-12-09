"""Dataset registry discovery. Dataset classes are imported only when requested."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from mlae.registry import RegistryError, load_registry


PROJECT_ROOT = Path(__file__).resolve().parents[3]
REGISTRY_PATH = PROJECT_ROOT / "configs" / "datasets" / "registry.yaml"


@lru_cache(maxsize=1)
def catalog():
    entries = load_registry([REGISTRY_PATH])
    return {identifier: entry.payload for identifier, entry in entries.items()}


def dataset_aliases() -> dict[str, str]:
    aliases = {}
    for identifier, entry in catalog().items():
        for alias in entry.get("aliases", []):
            if alias != identifier:
                aliases[alias] = identifier
    return aliases


def resolve_dataset_name(name: str) -> str:
    if name in catalog():
        return name
    canonical = dataset_aliases().get(name)
    if canonical is None:
        raise ValueError(f"unknown dataset: {name}")
    return canonical


def dataset_spec(name: str) -> dict:
    return catalog()[resolve_dataset_name(name)]


def available_datasets(include_aliases: bool = False) -> tuple[str, ...]:
    names = list(catalog())
    if include_aliases:
        names.extend(dataset_aliases())
    return tuple(sorted(names))
