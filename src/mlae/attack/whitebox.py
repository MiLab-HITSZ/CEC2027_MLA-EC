"""Differentiable objective calculations, imported only for white-box runs."""
import torch


def classification_loss(scores, objective):
    labels = objective._original_labels if objective._untargeted else objective._target_labels
    target = torch.tensor(labels.copy(), device=scores.device, dtype=scores.dtype)
    mask = torch.tensor(objective._mask.copy(), device=scores.device, dtype=scores.dtype)
    if objective._untargeted:
        return -(torch.nn.functional.binary_cross_entropy(
            scores.clamp(1e-7, 1-1e-7), target.expand_as(scores), reduction="none") * mask).sum(1)
    # Negative targets must cross the inclusive label threshold.
    margin = max(objective._margin, torch.finfo(scores.dtype).eps)
    return (torch.relu(margin - (2 * target - 1) * (scores - objective._threshold)) * mask).sum(1)


def ranking_loss(scores, objective):
    pairs = objective._pairs
    return torch.relu(objective._margin -
                      (scores[:, pairs[:, 0]] - scores[:, pairs[:, 1]])).sum(1)
