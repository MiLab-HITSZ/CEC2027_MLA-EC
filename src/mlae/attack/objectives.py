"""Pure objective calculations over previously acquired feedback."""
from __future__ import annotations
import numpy as np
from .types import AttackTask, FeedbackType, ScoreFeedback, DecisionFeedback


class ClassificationObjective:
    task = AttackTask.CLASSIFICATION

    def __init__(self, sample, config):
        self._target_labels = sample.target_labels
        self._original_labels = sample.original_labels
        self._mask = sample.target_mask
        self._threshold = config.threshold
        self._margin = config.margin
        self._untargeted = config.untargeted
        self._min_flips = config.min_flips
        self.feedback_type = (FeedbackType.LABELS if config.access == "decision_based" else FeedbackType.SCORES)

    def tensor_loss(self, scores):
        from .whitebox import classification_loss
        return classification_loss(scores, self)

    def _labels(self, feedback):
        if isinstance(feedback, DecisionFeedback):
            labels = feedback.labels
        elif isinstance(feedback, ScoreFeedback):
            labels = feedback.scores >= self._threshold
        else:
            raise TypeError("unsupported feedback")
        if labels.shape[1] != len(self._mask):
            raise ValueError("feedback class count mismatch")
        return labels

    def succeeded(self, feedback):
        labels = self._labels(feedback)
        if self._untargeted:
            return ((labels != self._original_labels) & self._mask).sum(1) >= self._min_flips
        return ~((labels != self._target_labels) & self._mask).any(1)

    def components(self, feedback):
        labels = self._labels(feedback)
        if self._untargeted:
            changed = ((labels != self._original_labels) & self._mask).sum(1)
            return np.maximum(self._min_flips - changed, 0).astype(np.float32)[:, None]
        if isinstance(feedback, DecisionFeedback):
            return ((labels != self._target_labels) & self._mask).astype(np.float32)
        signed = 2 * self._target_labels.astype(np.float32) - 1
        return (np.maximum(self._margin - signed * (feedback.scores - self._threshold), 0) * self._mask).astype(np.float32)


class RankingObjective:
    task = AttackTask.RANKING
    feedback_type = FeedbackType.SCORES

    def __init__(self, sample, config):
        if sample.ranking_pairs is None:
            raise ValueError("ranking requires explicit pairs")
        self._pairs = sample.ranking_pairs
        self._margin = config.margin

    def tensor_loss(self, scores):
        from .whitebox import ranking_loss
        return ranking_loss(scores, self)

    def components(self, feedback):
        if not isinstance(feedback, ScoreFeedback):
            raise TypeError("ranking requires score feedback")
        p = self._pairs
        return np.maximum(self._margin - (feedback.scores[:, p[:, 0]] - feedback.scores[:, p[:, 1]]), 0)

    def succeeded(self, feedback):
        return (self.components(feedback) == 0).all(1)
