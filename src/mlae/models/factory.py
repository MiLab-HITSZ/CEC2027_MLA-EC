"""Registry-driven model construction with architecture-specific runtime adapters.

The factory owns routing, checkpoint selection and public output contracts. Model
architecture and checkpoint compatibility live in each model's runtime adapter.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any


def _canonical_model_id(model_id: str) -> str:
    from mlae.models.registry import model_aliases

    return model_aliases().get(model_id, model_id)


def build_trained_model(
    model_name: str,
    dataset,
    checkpoint: str | Path,
    profile: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
):
    """Build a registered model from a selected checkpoint.

    The caller resolves dataset/checkpoint policy. Runtime adapters own model
    reconstruction and checkpoint compatibility; this factory only routes by
    model identity and enforces the adapter's output contract.
    """
    from mlae.models.registry import load_runtime_adapter

    model_id = _canonical_model_id(model_name)
    adapter = load_runtime_adapter(model_id)
    builder = getattr(adapter, "build_trained_model", None)
    if builder is None:
        raise TypeError(
            f"Runtime adapter for {model_id!r} has no build_trained_model()"
        )

    checkpoint_path = Path(checkpoint).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Model checkpoint does not exist: {checkpoint_path}")

    network, output_mode = builder(
        dataset=dataset,
        checkpoint=checkpoint_path,
        profile=profile,
        metadata=metadata or {},
    )
    if output_mode not in {"logits", "probabilities"}:
        raise ValueError(
            f"Runtime adapter for {model_id!r} returned invalid output mode "
            f"{output_mode!r}"
        )
    expected_modes = (profile or {}).get("output_modes", {})
    dataset_name = dataset.name()
    expected_mode = expected_modes.get(
        dataset_name, expected_modes.get("default")
    )
    if expected_mode is not None and output_mode != expected_mode:
        raise RuntimeError(
            f"Profile output mode {expected_mode!r} disagrees with "
            f"{model_id}/{dataset_name} adapter output mode {output_mode!r}"
        )
    return network, output_mode


class ProbabilityAdapter(__import__("torch").nn.Module):
    """Expose probabilities while keeping perturbation inputs in raw [0, 1]."""

    def __init__(self, network, output_mode: str, normalize_input: bool = False):
        import torch

        super().__init__()
        if output_mode not in {"logits", "probabilities"}:
            raise ValueError(f"Unsupported model output mode: {output_mode}")
        self.network = network
        self.output_mode = output_mode
        self.normalize_input = bool(normalize_input)
        self._mlae_checkpoint_report = getattr(
            network, "_mlae_checkpoint_report", None
        )
        self.register_buffer(
            "mean",
            torch.tensor(
                [0.485, 0.456, 0.406], dtype=torch.float32
            ).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "std",
            torch.tensor(
                [0.229, 0.224, 0.225], dtype=torch.float32
            ).view(1, 3, 1, 1),
        )

    def forward(self, images):
        import torch

        if self.normalize_input:
            images = (images - self.mean) / self.std
        output = self.network(images)
        if isinstance(output, (tuple, list)):
            output = output[0]
        if self.output_mode == "logits":
            output = torch.sigmoid(output)
        return output
