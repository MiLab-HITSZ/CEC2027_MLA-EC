"""Query2Label runtime adapter for its declared architecture and normalization."""
from __future__ import annotations

from pathlib import Path


def add_training_arguments(parser):
    parser.add_argument(
        "--q2l-backbone",
        default="resnet101",
        choices=("resnet18", "resnet34", "resnet50", "resnet101", "CvT_w24"),
        help="Q2L visual backbone (independent for each dataset)",
    )
    parser.add_argument(
        "--q2l-backbone-pretrained-path",
        type=Path,
        default=None,
        help="Local pretrained visual-backbone checkpoint; only for Q2L",
    )


def validate_training_args(args, parser, dataset_name, image_size):
    path = args.q2l_backbone_pretrained_path
    if path is not None:
        if not path.is_file():
            parser.error("Q2L backbone file does not exist: " + str(path))
        if not args.pretrained:
            parser.error("--q2l-backbone-pretrained-path requires --pretrained")
    if (
        args.q2l_backbone == "CvT_w24"
        and args.pretrained
        and path is None
        and not any((args.resume_path, args.warmstart_path))
    ):
        parser.error(
            "CvT_w24 pretrained initialization requires "
            "--q2l-backbone-pretrained-path pointing to local CvT weights"
        )


def prepare_training_context(args, dataset_name, image_size):
    from mlae.models.standard_multilabel.query2labels.model.config import (
        Q2LModelConfig,
    )

    config = Q2LModelConfig(
        backbone=args.q2l_backbone,
        image_size=image_size,
        backbone_pretrained_path=(
            str(args.q2l_backbone_pretrained_path.resolve())
            if args.q2l_backbone_pretrained_path is not None else None
        ),
    )
    # Fail before output creation or GPU allocation on invalid architecture shapes.
    config.to_runtime_args(num_classes=1, pretrained=args.pretrained)
    return {"q2l_config": config}


def training_model_options(args, context):
    return {"q2l_config": context["q2l_config"]}


def training_manifest_fields(args, context, train_set):
    config = context.get("q2l_config")
    if config is None:
        return {}
    from mlae.models.registry import load_checkpoint_adapter
    metadata = load_checkpoint_adapter("query2labels").architecture_metadata(
        config, train_set.get_number_classes()
    )
    return {
        "backbone": config.backbone,
        "model_config": config.to_dict(),
        "architecture_metadata": metadata,
    }


def dry_run_fields(args, context, train_set):
    return training_manifest_fields(args, context, train_set)


def build_training_model(
    dataset,
    num_classes,
    pretrained=False,
    q2l_config=None,
    backbone="resnet101",
    image_size=None,
    **_options,
):
    import importlib.util

    if importlib.util.find_spec("einops") is None:
        raise RuntimeError(
            "query2labels requires the missing dependency 'einops'. "
            "Install its pinned compatible version in the training environment."
        )
    from mlae.models.standard_multilabel.query2labels.model import build_model

    return build_model(
        dataset=dataset,
        num_classes=int(num_classes),
        pretrained=pretrained,
        backbone=backbone,
        image_size=image_size,
        config=q2l_config,
    ), "logits"


def build_trained_model(dataset, checkpoint, profile=None, metadata=None):
    from mlae.models._shared.checkpoint import (
        attach_checkpoint_report,
        load_checkpoint,
        strict_load,
    )
    from mlae.models.standard_multilabel.query2labels.model.config import (
        Q2LModelConfig,
    )

    dataset_name = dataset.name()
    payload, state = load_checkpoint(checkpoint)
    architecture = payload.get("architecture", {}) if isinstance(payload, dict) else {}
    if architecture:
        if architecture.get("family") != "query2labels":
            raise RuntimeError("Q2L checkpoint architecture family is incompatible")
        if int(architecture.get("num_classes", -1)) != dataset.get_number_classes():
            raise RuntimeError("Q2L checkpoint class count is incompatible")
        expected_size = int((metadata or {}).get("image_size", 448))
        if int(architecture.get("image_size", -1)) != expected_size:
            raise RuntimeError("Q2L checkpoint image size is incompatible")
        config_data = architecture.get("config", {})
        if not config_data:
            raise RuntimeError("Q2L checkpoint architecture metadata has no config")
        config = Q2LModelConfig(**config_data)
    else:
        config = Q2LModelConfig(
            backbone="resnet101",
            image_size=int((metadata or {}).get("image_size", 448)),
        )

    network, output_mode = build_training_model(
        dataset,
        dataset.get_number_classes(),
        pretrained=False,
        q2l_config=config,
    )
    report = strict_load(network, state, checkpoint)
    attach_checkpoint_report(network, report)
    return network, output_mode


def build_trained_variant(dataset, checkpoint, variant=None, **options):
    from mlae.models._shared.checkpoint import (
        attach_checkpoint_report,
        load_checkpoint,
        strict_load,
    )

    network, output_mode = build_training_model(
        dataset,
        dataset.get_number_classes(),
        pretrained=False,
        **options,
    )
    _payload, state = load_checkpoint(checkpoint)
    report = strict_load(network, state, checkpoint)
    attach_checkpoint_report(network, report)
    return network, output_mode
