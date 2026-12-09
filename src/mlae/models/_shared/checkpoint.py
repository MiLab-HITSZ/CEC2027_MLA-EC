"""Shared, strict checkpoint loading helpers for model runtime adapters."""
from __future__ import annotations

from pathlib import Path
from typing import Any


def strip_module_prefix(state: dict[str, Any]) -> dict[str, Any]:
    """Remove a uniform DataParallel prefix without rewriting mixed-key states."""
    if state and all(isinstance(key, str) and key.startswith("module.") for key in state):
        return {key[7:]: value for key, value in state.items()}
    return state


def load_checkpoint(path: str | Path):
    """Load a checkpoint on CPU and return its payload plus normalized state dict."""
    import torch

    checkpoint_path = Path(path).expanduser().resolve()
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict):
        state = payload.get("state_dict", payload.get("model", payload))
    else:
        state = payload
    if not isinstance(state, dict):
        raise TypeError(f"Checkpoint does not contain a state dict: {checkpoint_path}")
    return payload, strip_module_prefix(state)


def strict_load(module, state: dict[str, Any], checkpoint: str | Path, selected_weights=None):
    """Load all model tensors strictly and attach an auditable success record."""
    incompatible = module.load_state_dict(state, strict=True)
    report = {
        "strict": True,
        "checkpoint": str(Path(checkpoint).expanduser().resolve()),
        "state_tensors": len(state),
        "missing_keys": list(incompatible.missing_keys),
        "unexpected_keys": list(incompatible.unexpected_keys),
    }
    if selected_weights is not None:
        report["selected_weights"] = str(selected_weights)
    module._mlae_checkpoint_report = report
    return report


def attach_checkpoint_report(module, report):
    """Attach a load report to the public wrapper returned by an adapter."""
    module._mlae_checkpoint_report = dict(report)
    return module
