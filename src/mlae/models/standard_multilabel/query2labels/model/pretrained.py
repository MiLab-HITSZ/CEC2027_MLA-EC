"""Explicit, validated CvT backbone initialization from local checkpoints.

Supports both ImageNet CvT backbone snapshots (unprefixed state keys) and
previously trained Q2L checkpoints (backbone.0. prefixed keys). The class head
is deliberately excluded: label classes are dataset-specific.
"""
from collections import OrderedDict


def select_cvt_backbone_state(source, target):
    """Select matching tensors and reject partial/incompatible initializations.

    The upstream loader used strict=False, which can silently report success
    when no CvT weights match. This check is used only for explicitly supplied
    pretraining paths; the historical upstream loader remains compatible.
    """
    candidate_prefixes = (
        "", "backbone.0.", "module.backbone.0.",
        "model.backbone.0.", "module.", "model.",
    )
    required = {
        key: value for key, value in target.items()
        if not key.startswith("head.")
    }
    best = OrderedDict()
    best_prefix = ""
    for prefix in candidate_prefixes:
        matched = OrderedDict(
            (key, source[prefix + key])
            for key, value in required.items()
            if prefix + key in source
            and hasattr(source[prefix + key], "shape")
            and tuple(source[prefix + key].shape) == tuple(value.shape)
        )
        if len(matched) > len(best):
            best, best_prefix = matched, prefix

    missing = set(required) - set(best)
    # The backbone is expected to be fully initialized. A few non-learned
    # BN counters may be absent in older checkpoints.
    substantial_missing = [
        key for key in missing if not key.endswith("num_batches_tracked")
    ]
    if substantial_missing or not best:
        raise ValueError(
            "CvT pretrained backbone checkpoint is incompatible: matched "
            "{}/{} non-head tensors (prefix={!r}); missing examples={}".format(
                len(best), len(required), best_prefix,
                sorted(substantial_missing)[:10],
            )
        )
    return best
