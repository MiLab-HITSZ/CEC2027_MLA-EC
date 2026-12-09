"""ML-Decoder runtime adapter for training and selected checkpoints."""
from __future__ import annotations

from pathlib import Path


def add_training_arguments(parser):
    parser.add_argument(
        "--ml-decoder-backend",
        choices=("timm", "official"),
        default="timm",
        help="official=original ML-Decoder architecture/weights; timm=legacy architecture",
    )
    parser.add_argument(
        "--ml-decoder-model-path",
        type=Path,
        default=None,
        help="ML-Decoder official checkpoint; COCO14 model-zoo default if omitted",
    )


def validate_training_args(args, parser, dataset_name, image_size):
    if args.ml_decoder_model_path is not None and args.ml_decoder_backend != "official":
        parser.error("--ml-decoder-model-path requires --ml-decoder-backend official")
    if (
        args.ml_decoder_backend == "official"
        and (args.pretrained or args.pretrained_path)
    ):
        parser.error(
            "Official ML-Decoder initializes from its checkpoint; "
            "do not also set --pretrained/path"
        )
    if args.ml_decoder_model_path is not None and not args.ml_decoder_model_path.is_file():
        parser.error("ML-Decoder model file does not exist: " + str(args.ml_decoder_model_path))


def uses_internal_pretrained(args):
    return args.ml_decoder_backend == "official"


def prepare_training_context(args, dataset_name, image_size):
    if args.ml_decoder_backend == "timm":
        import importlib.util
        if importlib.util.find_spec("timm") is None:
            raise RuntimeError(
                "ml_decoder requires the missing dependency 'timm'. "
                "Install its pinned compatible version before training."
            )
        return {"ml_decoder_initial_checkpoint": None}

    from mlae.models.standard_multilabel.ml_decoder.runtime.models import (
        default_pretrained_checkpoint,
    )
    checkpoint = args.ml_decoder_model_path or default_pretrained_checkpoint()
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Missing official ML-Decoder checkpoint: {checkpoint}"
        )
    return {"ml_decoder_initial_checkpoint": str(checkpoint.resolve())}


def training_model_options(args, context):
    # Use the exact checkpoint resolved and verified during preflight. This
    # avoids a second path lookup between validation and model construction.
    return {
        "ml_decoder_backend": args.ml_decoder_backend,
        "ml_decoder_model_path": context.get("ml_decoder_initial_checkpoint"),
    }


def dry_run_fields(args, context, train_set):
    return {"ml_decoder_backend": args.ml_decoder_backend}


def training_manifest_fields(args, context, train_set):
    return {
        "ml_decoder_backend": args.ml_decoder_backend,
        "ml_decoder_initial_checkpoint": (
            context.get("ml_decoder_initial_checkpoint")
            or ("auto_official_checkpoint" if args.ml_decoder_backend == "official" else None)
        ),
        "class_names": (
            list(train_set.classes) if hasattr(train_set, "classes") else None
        ),
    }


def build_training_model(
    dataset,
    num_classes,
    pretrained=False,
    ml_decoder_backend="timm",
    ml_decoder_model_path=None,
    **_options,
):
    from mlae.models.standard_multilabel.ml_decoder.runtime.models import create_model

    if ml_decoder_backend == "official":
        ordered_labels = None
        if dataset.name() == "coco2017":
            ordered_labels = [None] * int(num_classes)
            for label, index in dataset.cat2idx.items():
                ordered_labels[index] = label
            if any(label is None for label in ordered_labels):
                raise ValueError("COCO2017 class indices are not complete")
        elif dataset.name() in ("mlrsnet", "foodseg103"):
            ordered_labels = list(dataset.classes)
        return create_model(
            model_name="tresnet_l",
            num_classes=int(num_classes),
            pretrained_backbone=False,
            backend="official",
            model_path=ml_decoder_model_path,
            class_names=ordered_labels,
        ), "logits"

    if ml_decoder_backend != "timm":
        raise ValueError(f"Unsupported ML-Decoder backend: {ml_decoder_backend}")
    return create_model(
        model_name="tresnet_l",
        num_classes=int(num_classes),
        pretrained_backbone=pretrained,
        backend="timm",
    ), "logits"


def build_trained_model(dataset, checkpoint, profile=None, metadata=None):
    import gc

    from mlae.models._shared.checkpoint import (
        attach_checkpoint_report,
        load_checkpoint,
        strict_load,
        strip_module_prefix,
    )
    from mlae.models.standard_multilabel.tresnet_asl.runtime.src.models.tresnet.tresnet import (
        Bottleneck,
        TResNet,
    )
    from mlae.models.standard_multilabel.ml_decoder.runtime.decoder import (
        add_ml_decoder_head,
    )

    dataset_name = dataset.name()
    payload, raw_state = load_checkpoint(checkpoint)
    selected_weights = "model"
    if dataset_name == "voc2012":
        manifest = payload.get("manifest", {})
        spec = manifest.get("spec", {})
        expected_size = int((metadata or {}).get("image_size", 448))
        if (
            spec.get("backbone") != "tresnet_l"
            or int(spec.get("image_size", -1)) != expected_size
            or int(spec.get("classes", -1)) != dataset.get_number_classes()
        ):
            raise RuntimeError(
                "VOC2012 ML-Decoder checkpoint manifest is incompatible"
            )
        history = payload.get("history") or []
        if not history:
            raise RuntimeError(
                "VOC2012 ML-Decoder checkpoint has no validation history"
            )
        last = history[-1]
        selected_weights = (
            "model"
            if float(last["regular_map"]) >= float(last["ema_map"])
            else "ema"
        )
        if selected_weights not in payload:
            raise RuntimeError(
                f"Selected ML-Decoder weights are missing: {selected_weights}"
            )
        state = strip_module_prefix(payload[selected_weights])
    else:
        state = raw_state

    classes = int(dataset.get_number_classes())
    backbone = TResNet(
        layers=[3, 4, 23, 3],
        in_chans=3,
        num_classes=classes,
        width_factor=1.0,
        first_two_layers=Bottleneck,
    )
    network = add_ml_decoder_head(
        backbone,
        num_classes=classes,
        num_of_groups=-1,
        decoder_embedding=768,
        zsl=0,
    )
    report = strict_load(
        network, state, checkpoint, selected_weights=selected_weights
    )
    attach_checkpoint_report(network, report)
    del payload, raw_state, state, backbone
    gc.collect()
    return network, "logits"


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
