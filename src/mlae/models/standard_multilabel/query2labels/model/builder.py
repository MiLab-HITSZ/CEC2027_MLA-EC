"""Build Q2L models through a stable MLAE-facing API."""
from mlae.models.standard_multilabel.query2labels.model.config import (
    DEFAULT_BACKBONE,
    Q2LModelConfig,
)


def build_model(
    dataset,
    num_classes,
    pretrained=False,
    backbone=DEFAULT_BACKBONE,
    image_size=None,
    config=None,
    backbone_pretrained_path=None,
):
    """Construct Q2L while keeping its upstream implementation untouched.

    dataset may expose mlae_image_size; this preserves the unified training
    pipeline's existing image-size override behavior.
    """
    if config is None:
        resolved_size = image_size
        if resolved_size is None:
            resolved_size = getattr(dataset, "mlae_image_size", 448)
        config = Q2LModelConfig(
            backbone=backbone, image_size=resolved_size,
            backbone_pretrained_path=backbone_pretrained_path,
        )
    elif isinstance(config, dict):
        values = dict(config)
        values.setdefault("backbone", backbone)
        values.setdefault(
            "image_size",
            image_size if image_size is not None
            else getattr(dataset, "mlae_image_size", 448),
        )
        if backbone_pretrained_path is not None:
            values["backbone_pretrained_path"] = backbone_pretrained_path
        config = Q2LModelConfig(**values)
    elif not isinstance(config, Q2LModelConfig):
        raise TypeError("config must be a Q2LModelConfig or a mapping")

    if isinstance(config, Q2LModelConfig) and (
        image_size is not None or backbone_pretrained_path is not None
    ):
        from dataclasses import replace
        overrides = {}
        if image_size is not None:
            overrides["image_size"] = image_size
        if backbone_pretrained_path is not None:
            overrides["backbone_pretrained_path"] = backbone_pretrained_path
        config = replace(config, **overrides)

    runtime_args = config.to_runtime_args(
        num_classes=num_classes,
        pretrained=pretrained,
    )

    # Import lazily: legacy model dependencies load only when Q2L is built.
    from mlae.models.standard_multilabel.query2labels.runtime.lib.models.query2label import (
        build_q2l,
    )
    return build_q2l(runtime_args)
