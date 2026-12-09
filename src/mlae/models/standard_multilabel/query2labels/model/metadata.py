"""Serializable, exact Q2L architecture descriptions for model checkpoints."""
from pathlib import Path

from mlae.models.standard_multilabel.query2labels.model.config import Q2LModelConfig


_RESNET_LAYERS = {
    "resnet18": [2, 2, 2, 2],
    "resnet34": [3, 4, 6, 3],
    "resnet50": [3, 4, 6, 3],
    "resnet101": [3, 4, 23, 3],
}


def backbone_architecture(config):
    """Record the actual ResNet depth or upstream CvT YAML stage specification."""
    if config.backbone in _RESNET_LAYERS:
        return {
            "family": "ResNet",
            "variant": config.backbone,
            "block": ("BasicBlock" if config.backbone in ("resnet18", "resnet34")
                      else "Bottleneck"),
            "stage_blocks": _RESNET_LAYERS[config.backbone],
            "output_channels": config.resolved_hidden_dim(),
            "normalization": "FrozenBatchNorm2d",
            "features": "layer4",
        }
    if config.backbone == "CvT_w24":
        from mlae.models.standard_multilabel.query2labels.model.cvt_config import (
            load_cvt_config,
        )
        yaml_path = (
            Path(__file__).resolve().parents[1]
            / "runtime/lib/models/cls_cvt/cvt-w24-384x384.yaml"
        )
        cfg = load_cvt_config(yaml_path)
        return {
            "family": "CvT",
            "variant": "CvT_w24",
            "yaml": yaml_path.name,
            "spec": dict(cfg.MODEL.SPEC),
            "output_channels": config.resolved_hidden_dim(),
            "features": "forward_features",
        }
    # Other architectures remain constructible using the Python model API,
    # but are not yet exposed as CLI-selectable trained baselines.
    return {
        "family": "upstream",
        "variant": config.backbone,
        "output_channels": config.resolved_hidden_dim(),
    }


def architecture_metadata(config, num_classes):
    """Describe all shape-affecting Q2L model settings and input semantics."""
    if not isinstance(config, Q2LModelConfig):
        raise TypeError("config must be Q2LModelConfig")
    # Validate dimensions just as the model builder does.
    config.to_runtime_args(num_classes, pretrained=False)
    resolved = config.to_dict()
    hidden = resolved["hidden_dim"]
    return {
        "schema_version": 1,
        "family": "query2labels",
        "implementation": (
            "mlae.models.standard_multilabel.query2labels."
            "runtime.lib.models.query2label.Qeruy2Label"
        ),
        "backbone": config.backbone,
        "backbone_details": backbone_architecture(config),
        "num_classes": int(num_classes),
        "image_size": int(config.image_size),
        "input": {
            "channels": 3,
            "height": int(config.image_size),
            "width": int(config.image_size),
            "normalization": "imagenet_mean_std",
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        "label_queries": {
            "count": int(num_classes),
            "embedding_dim": int(hidden),
        },
        "transformer": {
            "hidden_dim": int(hidden),
            "nheads": int(config.nheads),
            "feedforward_dim": int(resolved["dim_feedforward"]),
            "encoder_layers": int(config.enc_layers),
            "decoder_layers": int(config.dec_layers),
            "dropout": float(config.dropout),
            "pre_norm": bool(config.pre_norm),
            "keep_other_self_attn_dec": bool(config.keep_other_self_attn_dec),
            "keep_first_self_attn_dec": bool(config.keep_first_self_attn_dec),
        },
        "positional_encoding": config.position_embedding,
        "input_projection": (
            "conv1x1" if config.keep_input_proj else "identity"
        ),
        "classifier": "GroupWiseLinear",
        "classifier_parameter_shapes": {
            "weight": [1, int(num_classes), int(hidden)],
            "bias": [1, int(num_classes)],
        },
        "backbone_pretrained_path": config.backbone_pretrained_path,
        "config": resolved,
    }
