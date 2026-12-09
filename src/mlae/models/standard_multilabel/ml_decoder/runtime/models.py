"""TResNet + ML-Decoder construction and checkpoint I/O.

The ``official`` backend uses the same TResNet implementation and checkpoint
key layout as Alibaba-MIIL/ML_Decoder. The ``timm`` backend is retained for
legacy MLAE checkpoints and is not interchangeable with official weights.
"""
from pathlib import Path
import os
from urllib.request import urlretrieve

import torch

from .decoder import add_ml_decoder_head


OFFICIAL_PRETRAIN_URL = (
    "https://miil-public-eu.oss-eu-central-1.aliyuncs.com/"
    "model-zoo/ML_Decoder/tresnet_l_pretrain_ml_decoder.pth"
)
OFFICIAL_COCO_MODEL_URL = (
    "https://miil-public-eu.oss-eu-central-1.aliyuncs.com/"
    "model-zoo/ML_Decoder/tresnet_l_COCO__448_90_0.pth"
)


def _url_cache_path(url) -> Path:
    resource_root = Path(os.environ.get("MLAE_RESOURCE_ROOT", "/home/dyy/mlae_resources"))
    return resource_root / "checkpoints" / "pretrained" / "ml_decoder" / Path(url).name


def default_pretrained_checkpoint() -> Path:
    """Prefer the official COCO model-zoo weights already present on this host.

    If the original pretraining-initialization checkpoint is later downloaded,
    prefer it over the task-finetuned COCO model-zoo checkpoint.
    """
    pretrain_init = _url_cache_path(OFFICIAL_PRETRAIN_URL)
    if pretrain_init.is_file():
        return pretrain_init
    project_root = Path(__file__).resolve().parents[6]
    coco_model_zoo = project_root / "checkpoints" / "ML_Decoder" / "models_zoo" / "tresnet_l_COCO__448_90_0.pth"
    if coco_model_zoo.is_file():
        return coco_model_zoo
    return pretrain_init


def _checkpoint_state(checkpoint):
    if isinstance(checkpoint, dict):
        state = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
    else:
        state = checkpoint
    if not isinstance(state, dict):
        raise TypeError("ML-Decoder checkpoint must contain a state dictionary")
    if state and all(key.startswith("module.") for key in state):
        state = {key[7:]: value for key, value in state.items()}
    return state


def _resolve_checkpoint_path(path):
    raw_path = str(path)
    if raw_path.startswith(("http://", "https://")):
        checkpoint_path = _url_cache_path(raw_path)
        if not checkpoint_path.is_file():
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            temporary_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".part")
            try:
                urlretrieve(raw_path, temporary_path)
                if temporary_path.stat().st_size < 1024:
                    raise RuntimeError("downloaded checkpoint is unexpectedly small")
                temporary_path.replace(checkpoint_path)
            except Exception as exc:
                temporary_path.unlink(missing_ok=True)
                raise RuntimeError(
                    "Could not download the official ML-Decoder checkpoint. "
                    f"Download it manually and place it at {checkpoint_path}. "
                    f"Upstream URL: {raw_path}. Cause: {exc}"
                ) from exc
        return checkpoint_path
    return Path(raw_path).expanduser().resolve()


def load_pretrained_checkpoint(model, path, class_names=None):
    """Load all shape-compatible official pretrained weights.

    This follows the upstream ``create_model(..., load_head=False)`` behavior:
    the task-specific ``head.fc`` classifier is excluded, while compatible
    backbone and ML-Decoder parameters are retained.
    """
    checkpoint_path = _resolve_checkpoint_path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            "Official ML-Decoder pretrained checkpoint is missing: "
            f"{checkpoint_path}\n"
            f"Download the official COCO model from {OFFICIAL_COCO_MODEL_URL} or "
            f"the upstream initialization checkpoint from {OFFICIAL_PRETRAIN_URL}, "
            "and place it at this path, or pass --model-path."
        )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    source = _checkpoint_state(checkpoint)
    target = model.state_dict()
    compatible = {
        key: value
        for key, value in source.items()
        if key in target
        and "head.fc" not in key
        and hasattr(value, "shape")
        and target[key].shape == value.shape
    }
    # In the COCO model-zoo checkpoint idx_to_class follows official COCO
    # category-ID order, while MLAE COCO2017 uses alphabetical category names.
    # The decoder's per-class query and classifier parameters MUST be reordered.
    # Never silently load a classifier with an incompatible or unknown order.
    class_order_status = "not_requested"
    class_specific = (
        "head.decoder.duplicate_pooling",
        "head.decoder.duplicate_pooling_bias",
        "head.decoder.query_embed.weight",
    )
    if class_names is not None:
        class_names = list(class_names)
        if len(class_names) != len(set(class_names)) or len(class_names) == 0:
            raise ValueError("Target ML-Decoder label names must be unique and nonempty")
        published_order = checkpoint.get("idx_to_class") if isinstance(checkpoint, dict) else None
        if published_order is None:
            for key in class_specific:
                compatible.pop(key, None)
            class_order_status = "unknown_source_order_class_parameters_reset"
        elif len(published_order) != len(class_names):
            # Large source vocabularies (e.g. OpenImages V6 with 9,605 labels)
            # cannot be aligned to a smaller target vocabulary. Do not parse or
            # index their class map; retain the shared decoder/backbone weights
            # and leave all target-specific query/classifier parameters random.
            for key in class_specific:
                compatible.pop(key, None)
            class_order_status = "different_class_count_class_parameters_reset"
        else:
            try:
                if isinstance(published_order, dict):
                    indexed_order = sorted(
                        (int(index), str(label))
                        for index, label in published_order.items()
                    )
                    indices = [index for index, _ in indexed_order]
                    if indices not in (
                        list(range(len(indexed_order))),
                        list(range(1, len(indexed_order) + 1)),
                    ):
                        raise ValueError("class indices are not contiguous")
                    source_order = [label for _, label in indexed_order]
                elif isinstance(published_order, (list, tuple)):
                    source_order = [str(label) for label in published_order]
                else:
                    raise TypeError("idx_to_class must be a mapping or sequence")
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("Malformed ML-Decoder idx_to_class mapping") from exc
            if len(set(source_order)) != len(source_order):
                raise ValueError("Duplicate labels in official ML-Decoder checkpoint")
            if set(source_order) == set(class_names):
                if any(key not in compatible for key in class_specific):
                    raise ValueError("Cannot align ML-Decoder head: missing class-specific weights")
                permutation = [source_order.index(label) for label in class_names]
                if (compatible[class_specific[0]].shape[0] != len(source_order)
                        or compatible[class_specific[0]].shape[-1] != 1
                        or compatible[class_specific[1]].shape[0] != len(source_order)
                        or compatible[class_specific[2]].shape[0] != len(source_order)):
                    raise ValueError("Cannot reorder grouped ML-Decoder classification head")
                for key in class_specific:
                    compatible[key] = compatible[key][permutation].clone()
                class_order_status = (
                    "aligned_unchanged" if permutation == list(range(len(source_order)))
                    else "reordered_by_class_names"
                )
            else:
                for key in class_specific:
                    compatible.pop(key, None)
                class_order_status = "different_labels_class_parameters_reset"
    backbone_keys = [key for key in compatible if key.startswith("body.")]
    expected_backbone_keys = [key for key in target if key.startswith("body.")]
    backbone_match_ratio = len(backbone_keys) / max(1, len(expected_backbone_keys))
    if backbone_match_ratio < 0.95:
        raise RuntimeError(
            "Checkpoint does not sufficiently match this TResNet variant: "
            f"loaded {len(backbone_keys)}/{len(expected_backbone_keys)} backbone tensors "
            f"({backbone_match_ratio:.1%}); refusing a partial/random backbone."
        )
    incompatible = model.load_state_dict(compatible, strict=False)
    decoder_keys = [key for key in compatible if key.startswith("head.decoder.")]
    expected_decoder_keys = [key for key in target if key.startswith("head.decoder.")]
    report = {
        "checkpoint": str(checkpoint_path),
        "loaded_keys": len(compatible),
        "loaded_backbone_keys": len(backbone_keys),
        "backbone_match_ratio": backbone_match_ratio,
        "loaded_decoder_keys": len(decoder_keys),
        "expected_decoder_keys": len(expected_decoder_keys),
        "missing_keys": len(incompatible.missing_keys),
        "unexpected_keys": len(incompatible.unexpected_keys),
        "class_order_status": class_order_status,
    }
    return report


def create_model(
    model_name="tresnet_l",
    num_classes=80,
    image_size=448,
    num_of_groups=-1,
    decoder_embedding=768,
    pretrained_backbone=True,
    model_path=None,
    apply_sigmoid=False,
    backend="timm",
    class_names=None,
):
    if backend == "official":
        from mlae.models.standard_multilabel.tresnet_asl.runtime.src.models.tresnet.tresnet import (
            BasicBlock,
            Bottleneck,
            TResNet,
        )

        # Match Alibaba-MIIL/ML_Decoder/src_files/models/tresnet/tresnet.py:
        # its TResNet-L and XL use Bottleneck blocks in the first two stages.
        official_specs = {
            "tresnet_m": ([3, 4, 11, 3], BasicBlock),
            "tresnet_l": ([3, 4, 23, 3], Bottleneck),
            "tresnet_xl": ([3, 8, 34, 5], Bottleneck),
        }
        if model_name not in official_specs:
            raise ValueError(f"Unsupported official TResNet variant: {model_name}")
        layers, first_two_layers = official_specs[model_name]
        base = TResNet(
            layers=layers,
            in_chans=3,
            num_classes=num_classes,
            width_factor=1.0,
            first_two_layers=first_two_layers,
        )
        model = add_ml_decoder_head(
            base,
            num_classes=num_classes,
            num_of_groups=num_of_groups,
            decoder_embedding=decoder_embedding,
            zsl=0,
        )
        default_path = default_pretrained_checkpoint()
        checkpoint_path = model_path or default_path
        if model_name != "tresnet_l" and Path(checkpoint_path).expanduser().resolve() == default_path.resolve():
            raise ValueError(
                "The bundled default ML-Decoder pretrain is TResNet-L. "
                f"Provide a matching {model_name} checkpoint with --model-path."
            )
        report = load_pretrained_checkpoint(model, checkpoint_path, class_names=class_names)
        print("[ML-Decoder] Official pretrained initialization: " + str(report), flush=True)
    elif backend == "timm":
        import timm

        backbone = timm.create_model(
            model_name,
            pretrained=pretrained_backbone and (not model_path),
            num_classes=num_classes,
        )
        model = add_ml_decoder_head(
            backbone,
            num_classes=num_classes,
            num_of_groups=num_of_groups,
            decoder_embedding=decoder_embedding,
            zsl=0,
        )
        if model_path:
            load_checkpoint(model, model_path)
    else:
        raise ValueError(f"Unknown ML-Decoder backend: {backend}")
    return torch.nn.Sequential(model, torch.nn.Sigmoid()) if apply_sigmoid else model


def load_checkpoint(model, path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = _checkpoint_state(checkpoint)
    model.load_state_dict(state, strict=True)
    return model


def save_checkpoint(
    model,
    ema_model,
    epoch,
    save_dir,
    is_best=False,
    best_model=None,
    best_weights="raw",
):
    folder = Path(save_dir)
    folder.mkdir(parents=True, exist_ok=True)
    torch.save({"epoch": epoch, "model": model.state_dict()}, folder / f"model_epoch{epoch}.pth")
    if ema_model is not None:
        ema_module = ema_model.module if hasattr(ema_model, "module") else ema_model
        torch.save(
            {"epoch": epoch, "model": ema_module.state_dict()},
            folder / f"model_ema_epoch{epoch}.pth",
        )
    if is_best:
        selected = best_model if best_model is not None else model
        torch.save(
            {
                "epoch": epoch,
                "model": selected.state_dict(),
                "selected_weights": best_weights,
            },
            folder / "model_best.pth",
        )
