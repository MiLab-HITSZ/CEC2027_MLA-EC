"""ML-LIW checkpoint layout and Inception backbone initialization."""
from __future__ import annotations

import hashlib
from pathlib import Path


def target_model(model):
    return model


def build_payload(model, architecture=None):
    return {"state_dict": target_model(model).state_dict()}


def load_pretrained(model, path):
    import torch

    path = Path(path).expanduser().resolve(strict=True)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        state = load_file(str(path), device="cpu")
    else:
        raw = torch.load(path, map_location="cpu", weights_only=False)
        state = raw.get("model", raw.get("state_dict", raw))
    state = {key.removeprefix("module."): value for key, value in state.items()}

    target = target_model(model)
    state = {
        "model." + key: value
        for key, value in state.items()
        if not key.startswith(("fc.", "AuxLogits.fc."))
    }
    required = {
        key for key in target.state_dict()
        if key.startswith("model.")
        and not key.startswith(("model.fc.", "model.AuxLogits.fc."))
    }
    own = target.state_dict()
    defaulted = sorted(
        key for key in required
        if key.endswith("num_batches_tracked") and key not in state
    )
    required -= set(defaulted)
    missing = sorted(key for key in required if key not in state)
    mismatched = sorted(
        key for key in required
        if key in state and state[key].shape != own[key].shape
    )
    if missing or mismatched or not required:
        raise ValueError(
            f"Pretrained backbone mismatch: missing={missing[:10]}, "
            f"shapes={mismatched[:10]}"
        )
    selected = {key: state[key] for key in required}
    target.load_state_dict(selected, strict=False)
    if not all(torch.equal(target.state_dict()[key], selected[key]) for key in required):
        raise RuntimeError("Loaded tensors differ from the pretrained checkpoint")

    head_digest = hashlib.sha256()
    for key, value in sorted(target.state_dict().items()):
        if key.startswith(("model.fc.",)):
            head_digest.update(key.encode())
            head_digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return {
        "path": str(path),
        "sha256": digest,
        "backbone_tensors": len(required),
        "backbone_coverage": 1.0,
        "head_initialization": "random",
        "target_head_sha256": head_digest.hexdigest(),
        "defaulted_batchnorm_counters": defaulted,
    }
