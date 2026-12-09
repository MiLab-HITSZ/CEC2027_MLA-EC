"""Q2L architecture metadata and checkpoint compatibility rules."""
from __future__ import annotations


def build_payload(model, architecture=None):
    payload = {"model": model.state_dict()}
    if architecture is not None:
        payload["architecture"] = architecture
    return payload


def architecture_metadata(config, num_classes):
    from mlae.models.standard_multilabel.query2labels.model.metadata import (
        architecture_metadata as build_metadata,
    )

    return build_metadata(config, num_classes)


def validate_resume_architecture(state, expected_architecture):
    saved_architecture = state.get(
        "architecture",
        (state.get("training_config") or {}).get("architecture"),
    )
    if saved_architecture is None:
        if expected_architecture.get("backbone") != "resnet101":
            raise ValueError(
                "Cannot resume a non-ResNet101 Q2L run from a checkpoint "
                "without verified architecture metadata"
            )
        return

    # A full training resume does not need the original source pretraining file;
    # compare the architecture, not the source initialization path.
    def network_config(architecture):
        config = dict(architecture.get("config") or {})
        config.pop("backbone_pretrained_path", None)
        return architecture.get("num_classes"), config

    if network_config(saved_architecture) != network_config(expected_architecture):
        raise ValueError("Resume Q2L architecture mismatch")
