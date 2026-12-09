"""ML-LIW runtime adapter: architecture construction and checkpoint loading."""
from __future__ import annotations

import pickle


def build_training_model(dataset, num_classes, pretrained=False, **_options):
    import torch
    from torchvision import models

    from mlae.models.standard_multilabel.ml_liw.runtime.training_models import (
        Inceptionv3Rank,
    )

    base = models.inception_v3(
        weights=(
            models.Inception_V3_Weights.IMAGENET1K_V1 if pretrained else None
        ),
        aux_logits=True,
        init_weights=False,
    )
    model = Inceptionv3Rank(base, int(num_classes))
    # Preserve the historical training/checkpoint key layout.
    model.model.aux_logits = False
    return model, "logits"


def build_inference_model(dataset, checkpoint, profile=None, metadata=None, **_options):
    from torch import nn
    from torchvision import models

    from mlae.models._shared.checkpoint import (
        attach_checkpoint_report,
        load_checkpoint,
        strict_load,
    )
    from mlae.models._shared.inference import PredictionAdapter
    from mlae.models.standard_multilabel.ml_liw.runtime.models import (
        Inceptionv3Rank,
    )

    dataset_name = dataset.name()
    classes = int(dataset.get_number_classes())
    _payload, state = load_checkpoint(checkpoint)

    if dataset_name == "coco2017":
        backbone = models.inception_v3(
            weights=None,
            aux_logits=True,
            transform_input=True,
            init_weights=False,
        )
        backbone.fc = nn.Linear(backbone.fc.in_features, classes)
        inference_state = {
            key.removeprefix("model."): value for key, value in state.items()
        }
        report = strict_load(backbone, inference_state, checkpoint)
        model = PredictionAdapter(backbone, list(range(classes)))
        attach_checkpoint_report(model, report)
    else:
        backbone = models.inception_v3(
            weights=None,
            aux_logits=True,
            transform_input=True,
            init_weights=False,
        )
        model = Inceptionv3Rank(backbone, classes)
        report = strict_load(model, state, checkpoint)

    return model, "probabilities"


def build_trained_model(dataset, checkpoint, profile=None, metadata=None):
    from mlae.models._shared.checkpoint import (
        attach_checkpoint_report,
        load_checkpoint,
        strict_load,
    )

    dataset_name = dataset.name()
    if dataset_name == "mlrsnet":
        model, output_mode = build_training_model(
            dataset, dataset.get_number_classes(), pretrained=False
        )
        _payload, state = load_checkpoint(checkpoint)
        target = model
        report = strict_load(target, state, checkpoint)
        attach_checkpoint_report(model, report)
        return model, output_mode

    return build_inference_model(
        dataset,
        checkpoint,
        profile=profile,
        metadata={"dataset": dataset_name},
    )


def build_trained_variant(dataset, checkpoint, variant=None, **options):
    from mlae.models._shared.checkpoint import (
        attach_checkpoint_report,
        load_checkpoint,
        strict_load,
    )

    model, output_mode = build_training_model(
        dataset,
        dataset.get_number_classes(),
        pretrained=False,
        **options,
    )
    _payload, state = load_checkpoint(checkpoint)
    report = strict_load(model, state, checkpoint)
    attach_checkpoint_report(model, report)
    return model, output_mode
