"""Canonical, import-light model registry.

The registry file contains model identities, lifecycle status, source metadata,
inference profiles and dynamically discovered training variants. It never imports
torch or model implementations during discovery.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from mlae.registry import RegistryError, load_registry


PROJECT_ROOT = Path(__file__).resolve().parents[3]
REGISTRY_PATH = PROJECT_ROOT / "configs" / "models" / "registry.yaml"


@lru_cache(maxsize=1)
def catalog() -> dict[str, Any]:
    if not REGISTRY_PATH.is_file():
        raise RegistryError(f"model registry does not exist: {REGISTRY_PATH}")

    document = yaml.safe_load(REGISTRY_PATH.read_text(encoding="utf-8")) or {}
    if not isinstance(document, dict) or document.get("schema_version") != 2:
        raise RegistryError(f"unsupported model registry schema: {REGISTRY_PATH}")

    entries = load_registry([REGISTRY_PATH])
    profiles = document.get("inference_profiles", {})
    variants = document.get("trained_variants", {})
    if not isinstance(profiles, dict):
        raise RegistryError("inference_profiles must be a mapping")
    if not isinstance(variants, dict):
        raise RegistryError("trained_variants must be a mapping")

    runtime_adapters = document.get("runtime_adapters", {})
    if not isinstance(runtime_adapters, dict):
        raise RegistryError("runtime_adapters must be a mapping")
    for model_id, module_path in runtime_adapters.items():
        if model_id not in entries:
            raise RegistryError(
                f"runtime adapter references unknown model {model_id!r}"
            )
        if not isinstance(module_path, str) or not module_path.strip():
            raise RegistryError(
                f"runtime adapter for {model_id!r} must be a module path"
            )

    checkpoint_adapters = document.get("checkpoint_adapters", {})
    if not isinstance(checkpoint_adapters, dict):
        raise RegistryError("checkpoint_adapters must be a mapping")
    for model_id, module_path in checkpoint_adapters.items():
        if model_id not in entries:
            raise RegistryError(
                f"checkpoint adapter references unknown model {model_id!r}"
            )
        if model_id not in runtime_adapters:
            raise RegistryError(
                f"checkpoint adapter for {model_id!r} has no runtime adapter"
            )
        if not isinstance(module_path, str) or not module_path.strip():
            raise RegistryError(
                f"checkpoint adapter for {model_id!r} must be a module path"
            )

    training_recipes = document.get("training_recipe_adapters", {})
    if not isinstance(training_recipes, dict):
        raise RegistryError("training_recipe_adapters must be a mapping")
    for model_id, module_path in training_recipes.items():
        if model_id not in entries:
            raise RegistryError(
                f"training recipe references unknown model {model_id!r}"
            )
        if model_id not in runtime_adapters:
            raise RegistryError(
                f"trainable model {model_id!r} has no runtime model adapter"
            )
        if not isinstance(module_path, str) or not module_path.strip():
            raise RegistryError(
                f"training recipe for {model_id!r} must be a module path"
            )

    for alias, profile in profiles.items():
        if not isinstance(alias, str) or not isinstance(profile, dict):
            raise RegistryError("each inference profile must be a named mapping")
        model_id = profile.get("model")
        if model_id not in entries:
            raise RegistryError(
                f"inference profile {alias!r} references unknown model {model_id!r}"
            )
        if alias not in entries[model_id].payload.get("aliases", []):
            raise RegistryError(
                f"inference profile {alias!r} is not declared by model {model_id!r}"
            )
        datasets = profile.get("datasets")
        if not isinstance(datasets, dict) or not datasets:
            raise RegistryError(
                f"inference profile {alias!r} must declare dataset metadata"
            )

    for name, variant in variants.items():
        if not isinstance(name, str) or not isinstance(variant, dict):
            raise RegistryError("each trained variant must be a named mapping")
        if variant.get("source_model") not in entries:
            raise RegistryError(
                f"trained variant {name!r} references an unknown source model"
            )
        if not isinstance(variant.get("image_size"), int) or variant["image_size"] < 1:
            raise RegistryError(f"trained variant {name!r} has an invalid image_size")

    benchmarks = document.get("benchmark_profiles", {})
    if not isinstance(benchmarks, dict):
        raise RegistryError("benchmark_profiles must be a mapping")
    for benchmark_name, benchmark in benchmarks.items():
        if not isinstance(benchmark_name, str) or not isinstance(benchmark, dict):
            raise RegistryError("each benchmark profile must be a named mapping")
        if not isinstance(benchmark.get("image_size"), int) or benchmark["image_size"] < 1:
            raise RegistryError(f"benchmark {benchmark_name!r} has an invalid image_size")
        model_profiles = benchmark.get("models")
        if not isinstance(model_profiles, dict) or not model_profiles:
            raise RegistryError(f"benchmark {benchmark_name!r} must declare models")
        for model_name, model_profile in model_profiles.items():
            if not isinstance(model_name, str) or not isinstance(model_profile, dict):
                raise RegistryError(f"invalid model profile in benchmark {benchmark_name!r}")
            model_id = model_profile.get("model_id")
            if model_id not in runtime_adapters:
                raise RegistryError(
                    f"{benchmark_name}/{model_name} references a model without "
                    f"a runtime adapter: {model_id!r}"
                )
            datasets = model_profile.get("datasets", [])
            if not isinstance(datasets, list) or any(
                not isinstance(dataset_name, str) or not dataset_name
                for dataset_name in datasets
            ):
                raise RegistryError(
                    f"{benchmark_name}/{model_name} has invalid dataset declarations"
                )
            output_modes = model_profile.get("output_modes", {})
            if not isinstance(output_modes, dict) or any(
                value not in {"logits", "probabilities"}
                for value in output_modes.values()
            ):
                raise RegistryError(
                    f"invalid output mode for {benchmark_name}/{model_name}"
                )
            for dataset_name in datasets:
                if output_modes.get(dataset_name, output_modes.get("default")) not in {
                    "logits", "probabilities"
                }:
                    raise RegistryError(
                        f"missing output mode for "
                        f"{benchmark_name}/{model_name}/{dataset_name}"
                    )
            normalizations = model_profile.get(
                "input_normalization_by_dataset",
                model_profile.get("input_normalization", "raw_0_1"),
            )
            valid_normalizations = {
                "raw_0_1",
                "imagenet_external",
                "imagenet_internal",
                "minus_one_to_one_internal",
            }
            if isinstance(normalizations, dict):
                if any(value not in valid_normalizations for value in normalizations.values()):
                    raise RegistryError(
                        f"invalid input normalization for {benchmark_name}/{model_name}"
                    )
            elif normalizations not in valid_normalizations:
                raise RegistryError(
                    f"invalid input normalization for {benchmark_name}/{model_name}"
                )

    document["entries"] = [entry.payload for entry in entries.values()]
    return document


def model_entries() -> dict[str, dict[str, Any]]:
    return {entry["id"]: entry for entry in catalog()["entries"]}


def model_aliases() -> dict[str, str]:
    aliases: dict[str, str] = {}
    for identifier, entry in model_entries().items():
        for alias in entry.get("aliases", []):
            if alias != identifier:
                aliases[alias] = identifier
    return aliases


def get_model(name: str) -> dict[str, Any]:
    entries = model_entries()
    identifier = name if name in entries else model_aliases().get(name)
    if identifier is None:
        raise ValueError(f"unknown model: {name}")
    return entries[identifier]


def inference_profiles() -> dict[str, dict[str, Any]]:
    return dict(catalog()["inference_profiles"])


def trained_variants() -> dict[str, dict[str, Any]]:
    return dict(catalog()["trained_variants"])


def benchmark_profile(name: str) -> dict[str, Any]:
    profiles = catalog().get("benchmark_profiles", {})
    if name not in profiles:
        raise ValueError(f"unknown model benchmark profile: {name}")
    return dict(profiles[name])


def runtime_adapters() -> dict[str, str]:
    """Return the canonical model-ID to runtime-adapter module mapping."""
    return dict(catalog().get("runtime_adapters", {}))


def load_runtime_adapter(model_id: str):
    """Import one model's adapter only when construction is requested."""
    import importlib

    module_path = runtime_adapters().get(model_id)
    if module_path is None:
        raise ValueError(f"no runtime adapter is registered for model {model_id!r}")
    return importlib.import_module(module_path)


def checkpoint_adapters() -> dict[str, str]:
    """Return model-specific checkpoint serialization/loading modules."""
    return dict(catalog().get("checkpoint_adapters", {}))


def load_checkpoint_adapter(model_id: str):
    """Import special checkpoint handling only for models that need it."""
    import importlib

    module_path = checkpoint_adapters().get(model_id)
    if module_path is None:
        raise ValueError(
            f"no special checkpoint adapter is registered for model {model_id!r}"
        )
    return importlib.import_module(module_path)


def training_recipe_adapters() -> dict[str, str]:
    """Return the canonical model-ID to training-recipe module mapping."""
    return dict(catalog().get("training_recipe_adapters", {}))


def load_training_recipe_adapter(model_id: str):
    """Import a model-specific optimization/loss strategy on demand."""
    import importlib

    module_path = training_recipe_adapters().get(model_id)
    if module_path is None:
        raise ValueError(
            f"no training recipe adapter is registered for model {model_id!r}"
        )
    return importlib.import_module(module_path)


import json

def trained_checkpoint(name: str, dataset: str):
    """Return only complete, non-smoke checkpoints produced by the native trainer."""
    spec = trained_variants().get(name)
    if spec is None or dataset in spec.get("excluded_datasets", []):
        return None

    from mlae.config import ResourcePaths

    folder = (
        ResourcePaths.from_environment().checkpoints
        / "legacy_repository"
        / spec["source_model"]
        / dataset
    )
    reports = [folder / "training_manifest.json"] + sorted(
        (folder / "retry_runs").glob("*/training_manifest.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for report in reports:
        checkpoint = report.with_name("model_best.pth")
        if not checkpoint.is_file() or checkpoint.stat().st_size < 4096:
            continue
        try:
            info = json.loads(report.read_text(encoding="utf-8"))
            if (
                info.get("model") == spec["source_model"]
                and info.get("dataset") == dataset
                and info.get("smoke") is False
                and info.get("checkpoint_file") == str(checkpoint)
                and info.get("epochs") == len(info.get("history", []))
                and info["epochs"] > 0
            ):
                return checkpoint
        except (OSError, ValueError, TypeError, KeyError):
            continue
    return None



def resolve_profile(name: str) -> str:
    """Resolve a configured inference profile or native trained variant."""
    profiles, variants = inference_profiles(), trained_variants()
    if name in profiles or name in variants:
        return name
    entry = model_entries().get(name)
    if entry is not None:
        for alias in entry.get("aliases", []):
            if alias in profiles:
                return alias
    for variant_name, variant in variants.items():
        if variant["source_model"] == name:
            return variant_name
    raise ValueError(f"No registered inference implementation: {name}")

def available_model_names() -> list[str]:
    index = {"inference": inference_profiles(), "trained_variants": trained_variants()}
    names = list(index["inference"])
    for name, spec in index["trained_variants"].items():
        if name not in names and any(
            trained_checkpoint(name, dataset) is not None
            for dataset in spec.get("probe_datasets", ())
        ):
            names.append(name)
    return names


def supports_dataset(model_name: str, dataset_name: str) -> bool:
    try:
        name = resolve_profile(model_name)
    except ValueError:
        return False

    if name in trained_variants():
        return trained_checkpoint(name, dataset_name) is not None
    return dataset_name in inference_profiles()[name]["datasets"]


def model_metadata(model_name: str, dataset_name: str) -> dict[str, Any]:
    name = resolve_profile(model_name)
    variants = trained_variants()
    if name in variants:
        checkpoint = trained_checkpoint(name, dataset_name)
        if checkpoint is None:
            raise ValueError(
                f"No verified complete trainer checkpoint for {name}/{dataset_name}"
            )
        from mlae.config import ResourcePaths

        resource_root = ResourcePaths.from_environment().root
        return {
            "image_size": variants[name]["image_size"],
            "aggregation": "single",
            "architecture": variants[name]["source_model"],
            "checkpoints": [str(checkpoint.relative_to(resource_root))],
        }

    entry = inference_profiles()[name]
    if dataset_name not in entry["datasets"]:
        raise ValueError(f"{name} has no local checkpoint for {dataset_name}")
    return dict(entry["datasets"][dataset_name], architecture=entry["architecture"])
