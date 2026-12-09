"""One charge-before-execution boundary and capability-specific oracle views."""
from __future__ import annotations
from dataclasses import dataclass
from threading import Lock
import numpy as np
from .types import (FeedbackType, ScoreFeedback, DecisionFeedback, immutable_array,
                    positive_integer)


class QueryBudgetExceeded(RuntimeError):
    pass


@dataclass(frozen=True)
class LedgerSnapshot:
    optimizer_queries: int
    judging_queries: int
    total_queries: int
    gradient_evaluations: int
    remaining: int


class QueryLedger:
    def __init__(self, budget):
        positive_integer(budget, "budget")
        self._budget = budget
        self._optimizer_queries = self._judging_queries = self._gradient_evaluations = 0
        self._lock = Lock()

    def charge_optimizer_queries(self, count):
        positive_integer(count, "count", 1)
        with self._lock:
            start = self._optimizer_queries
            if start + count > self._budget:
                raise QueryBudgetExceeded("query budget exhausted")
            self._optimizer_queries += count
            return start, self._optimizer_queries

    def charge_final(self, count=1):
        positive_integer(count, "count", 1)
        with self._lock:
            self._judging_queries += count

    def record_gradient(self, count):
        positive_integer(count, "count", 1)
        with self._lock:
            self._gradient_evaluations += count

    def snapshot(self):
        with self._lock:
            return LedgerSnapshot(self._optimizer_queries, self._judging_queries,
                                  self._optimizer_queries + self._judging_queries,
                                  self._gradient_evaluations,
                                  self._budget - self._optimizer_queries)

    remaining = property(lambda self: self.snapshot().remaining)
    optimizer_queries = property(lambda self: self.snapshot().optimizer_queries)
    judging_queries = property(lambda self: self.snapshot().judging_queries)
    total_queries = property(lambda self: self.snapshot().total_queries)
    gradient_evaluations = property(lambda self: self.snapshot().gradient_evaluations)


class QueryService:
    def __init__(self, backend, ledger, image_shape, class_count, threshold=0.5):
        self._backend = backend
        self._ledger = ledger
        self._image_shape = tuple(image_shape)
        self._class_count = class_count
        self._threshold = threshold
        self._observers = []

    def _validate_images(self, images):
        batch = np.asarray(images, dtype=np.float32)
        if batch.shape == self._image_shape:
            batch = batch[None]
        if batch.ndim != 4 or batch.shape[1:] != self._image_shape or not len(batch):
            raise ValueError("query requires nonempty complete images [N,C,H,W]")
        if not np.isfinite(batch).all():
            raise ValueError("query images must be finite")
        return batch.copy()

    def _validate_scores(self, scores, count):
        scores = np.asarray(scores, dtype=np.float32)
        if scores.shape != (count, self._class_count) or not np.isfinite(scores).all():
            raise ValueError("invalid backend scores")
        return scores

    def _feedback(self, scores, feedback_type):
        if FeedbackType(feedback_type) == FeedbackType.LABELS:
            return DecisionFeedback(scores >= self._threshold)
        return ScoreFeedback(scores)

    def _notify(self, batch, feedback, start, end):
        for observer in tuple(self._observers):
            observer(immutable_array(batch, np.float32), feedback, start, end)

    def query_optimizer(self, images, feedback_type=FeedbackType.SCORES):
        feedback_type = FeedbackType(feedback_type)
        batch = self._validate_images(images)
        start, end = self._ledger.charge_optimizer_queries(len(batch))
        scores = self._validate_scores(self._backend.predict(batch), len(batch))
        feedback = self._feedback(scores, feedback_type)
        self._notify(batch, feedback, start, end)
        return feedback

    def query_for_judging(self, image, feedback_type=FeedbackType.SCORES):
        feedback_type = FeedbackType(feedback_type)
        batch = self._validate_images(image)
        if len(batch) != 1:
            raise ValueError("final judging expects one image")
        self._ledger.charge_final()
        scores = self._validate_scores(self._backend.predict(batch), 1)
        return self._feedback(scores, feedback_type)

    def add_observer(self, callback):
        if not callable(callback):
            raise TypeError("observer must be callable")
        if callback not in self._observers:
            self._observers.append(callback)

    def remove_observer(self, callback):
        if callback in self._observers:
            self._observers.remove(callback)

    def ledger_snapshot(self):
        return self._ledger.snapshot()

    def _differentiate(self, images, objective=None):
        batch = self._validate_images(images)
        if not hasattr(self._backend, "differentiate"):
            raise TypeError("white-box access requires a differentiable backend")
        start, end = self._ledger.charge_optimizer_queries(len(batch))
        # Backend differentiates one forward, so it cannot hide extra predictions.
        scores, value = self._backend.differentiate(batch, objective)
        scores = self._validate_scores(scores, len(batch))
        if objective is None:
            jacobian = np.asarray(value, dtype=np.float32)
            if jacobian.shape != (len(batch), self._class_count, int(np.prod(self._image_shape))) or not np.isfinite(jacobian).all():
                raise ValueError("invalid score Jacobian")
            result = (scores, jacobian)
        else:
            loss, gradient = value
            loss, gradient = np.asarray(loss), np.asarray(gradient)
            if loss.shape != (len(batch),) or gradient.shape != (len(batch), int(np.prod(self._image_shape))):
                raise ValueError("invalid loss/gradient shape")
            if not np.isfinite(loss).all() or not np.isfinite(gradient).all():
                raise ValueError("invalid loss/gradient values")
            result = (loss, gradient)
        self._ledger.record_gradient(len(batch))
        self._notify(batch, ScoreFeedback(scores), start, end)
        return result


class _OracleView:
    __slots__ = ("__query", "__snapshot")

    def __init__(self, service, feedback_type):
        self.__query = lambda images: service.query_optimizer(images, feedback_type)
        self.__snapshot = service.ledger_snapshot

    def query(self, images):
        return self.__query(images)

    remaining = property(lambda self: self.__snapshot().remaining)
    evaluations = property(lambda self: self.__snapshot().optimizer_queries)


class ScoreOracle(_OracleView):
    __slots__ = ()

    def __init__(self, service):
        super().__init__(service, FeedbackType.SCORES)


class DecisionOracle(_OracleView):
    __slots__ = ()

    def __init__(self, service):
        super().__init__(service, FeedbackType.LABELS)


class WhiteBoxOracle(ScoreOracle):
    __slots__ = ("__differentiate",)

    def __init__(self, service):
        super().__init__(service)
        self.__differentiate = service._differentiate

    def gradient(self, images, objective):
        return self.__differentiate(images, objective)

    def score_jacobian(self, images):
        return self.__differentiate(images)
