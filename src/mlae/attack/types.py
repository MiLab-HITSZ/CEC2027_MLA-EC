"""Immutable attack facts and semantic types; no model/framework imports."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Mapping, Protocol, TypeVar
import numpy as np

ImageTensor = ImageBatch = PerturbationVector = PerturbationBatch = np.ndarray
ScoreMatrix = LabelMatrix = LabelVector = MaskVector = np.ndarray
ObjectiveComponents = SuccessMask = FeasibilityMask = np.ndarray
GradientBatch = JacobianBatch = RankingPairs = np.ndarray
QueryCount = int


class AttackAccess(str, Enum):
    SCORE_BASED = "score_based"
    DECISION_ONLY = "decision_based"
    WHITE_BOX = "white_box"


class AttackTask(str, Enum):
    CLASSIFICATION = "classification"
    RANKING = "ranking"


class PerturbationNorm(str, Enum):
    L2 = "l2"
    LINF = "linf"


class FeedbackType(str, Enum):
    SCORES = "scores"
    LABELS = "labels"


def immutable_array(value, dtype):
    # bytes-backed arrays cannot be made writable via setflags().
    array = np.asarray(value, dtype=dtype)
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def positive_integer(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def binary_array(value, name):
    array = np.asarray(value)
    if not np.isin(array, [0, 1]).all():
        raise ValueError(f"{name} must contain only binary values")
    return immutable_array(array, bool)


@dataclass(frozen=True)
class AttackSample:
    sample_id: str
    image: ImageTensor
    original_labels: LabelVector
    target_labels: LabelVector
    target_mask: MaskVector
    ranking_pairs: RankingPairs | None = None
    metadata: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "image", immutable_array(self.image, np.float32))
        for name in ("original_labels", "target_labels", "target_mask"):
            object.__setattr__(self, name, binary_array(getattr(self, name), name))
        if self.ranking_pairs is not None:
            pairs = np.asarray(self.ranking_pairs)
            if not np.issubdtype(pairs.dtype, np.integer):
                raise ValueError("ranking pairs must be integer indices")
            object.__setattr__(self, "ranking_pairs", immutable_array(pairs, np.int64))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))
        self.validate()

    def validate(self):
        if not isinstance(self.sample_id, str) or not self.sample_id:
            raise ValueError("sample_id is required")
        if self.image.ndim != 3 or not self.image.size or not np.isfinite(self.image).all():
            raise ValueError("image must be finite, nonempty float32[C,H,W]")
        shape = self.target_labels.shape
        if len(shape) != 1 or not shape[0] or self.original_labels.shape != shape or self.target_mask.shape != shape:
            raise ValueError("labels and mask must have the same nonempty [K] shape")
        if not self.target_mask.any():
            raise ValueError("target mask must select at least one label")
        p = self.ranking_pairs
        if p is not None and (p.ndim != 2 or p.shape[1] != 2 or not len(p)
                              or np.any(p < 0) or np.any(p >= shape[0]) or np.any(p[:, 0] == p[:, 1])):
            raise ValueError("invalid ranking pairs")

    @property
    def dimension(self):
        return self.image.size

    def image_from_delta(self, delta):
        value = np.asarray(delta, dtype=np.float32)
        if value.shape != (self.dimension,) or not np.isfinite(value).all():
            raise ValueError("perturbation must be finite float32[D]")
        return self.image + value.reshape(self.image.shape)

    def copy_image(self):
        return self.image.copy()


@dataclass(frozen=True)
class AttackConfig:
    access: AttackAccess = AttackAccess.SCORE_BASED
    task: AttackTask = AttackTask.CLASSIFICATION
    max_queries: QueryCount = 10000
    epsilon: float = 77.62
    norm: PerturbationNorm = PerturbationNorm.L2
    threshold: float = 0.5
    margin: float = 0.
    untargeted: bool = False
    min_flips: int = 1
    pixel_min: float = 0.
    pixel_max: float = 1.

    def __post_init__(self):
        for name, enum in (("access", AttackAccess), ("task", AttackTask), ("norm", PerturbationNorm)):
            object.__setattr__(self, name, enum(getattr(self, name)))
        positive_integer(self.max_queries, "max_queries", 1)
        positive_integer(self.min_flips, "min_flips", 1)
        if not all(np.isfinite(getattr(self, n)) for n in ("epsilon", "threshold", "margin", "pixel_min", "pixel_max")):
            raise ValueError("configuration numbers must be finite")
        if self.epsilon < 0 or self.margin < 0 or not 0 <= self.threshold <= 1 or self.pixel_min >= self.pixel_max:
            raise ValueError("invalid objective/constraint configuration")
        if self.task == AttackTask.RANKING and (self.access == AttackAccess.DECISION_ONLY or self.untargeted):
            raise ValueError("ranking requires score access and explicit ranking pairs")


class OracleFeedback:
    @property
    def batch_size(self):
        return self._values.shape[0]

    @property
    def class_count(self):
        return self._values.shape[1]


@dataclass(frozen=True)
class ScoreFeedback(OracleFeedback):
    scores: ScoreMatrix

    def __post_init__(self):
        value = np.asarray(self.scores, dtype=np.float32)
        if value.ndim != 2 or not all(value.shape) or not np.isfinite(value).all():
            raise ValueError("scores must be finite nonempty [N,K]")
        object.__setattr__(self, "scores", immutable_array(value, np.float32))

    @property
    def _values(self):
        return self.scores


@dataclass(frozen=True)
class DecisionFeedback(OracleFeedback):
    labels: LabelMatrix

    def __post_init__(self):
        value = binary_array(self.labels, "labels")
        if value.ndim != 2 or not all(value.shape):
            raise ValueError("labels must be nonempty [N,K]")
        object.__setattr__(self, "labels", value)

    @property
    def _values(self):
        return self.labels


@dataclass(frozen=True)
class JudgeResult:
    feasible: bool
    success: bool


@dataclass(frozen=True)
class AttackResult:
    sample_id: str
    algorithm_id: str
    perturbation: PerturbationVector
    feasible: bool
    success: bool
    optimizer_queries: QueryCount
    judging_queries: QueryCount
    total_queries: QueryCount
    gradient_evaluations: QueryCount
    l2_distance: float
    linf_distance: float
    elapsed_seconds: float
    algorithm_seed: int
    problem_seed: int
    first_success_query: QueryCount | None = None

    def __post_init__(self):
        delta = immutable_array(self.perturbation, np.float32)
        if delta.ndim != 1 or not delta.size or not np.isfinite(delta).all():
            raise ValueError("invalid result perturbation")
        object.__setattr__(self, "perturbation", delta)
        for name in ("optimizer_queries", "judging_queries", "total_queries", "gradient_evaluations",
                     "algorithm_seed", "problem_seed"):
            positive_integer(getattr(self, name), name)
        if self.total_queries != self.optimizer_queries + self.judging_queries or (self.success and not self.feasible):
            raise ValueError("inconsistent result")
        if any(not np.isfinite(getattr(self, n)) or getattr(self, n) < 0
               for n in ("l2_distance", "linf_distance", "elapsed_seconds")):
            raise ValueError("invalid result metrics")
        if self.first_success_query is not None:
            positive_integer(self.first_success_query, "first_success_query", 1)
            if self.first_success_query > self.optimizer_queries:
                raise ValueError("first success exceeds optimizer queries")


OracleT = TypeVar("OracleT")


class ModelBackend(Protocol):
    def predict(self, images: ImageBatch) -> ScoreMatrix: ...


class AttackOracle(Protocol):
    def query(self, images: ImageBatch) -> OracleFeedback: ...
    @property
    def remaining(self) -> int: ...


class Objective(Protocol):
    task: AttackTask
    feedback_type: FeedbackType
    def components(self, feedback: OracleFeedback) -> ObjectiveComponents: ...
    def succeeded(self, feedback: OracleFeedback) -> SuccessMask: ...


class Constraint(Protocol):
    def feasible(self, delta, image): ...
    def distances(self, delta) -> tuple[float, float]: ...


class AttackAlgorithm(Protocol[OracleT]):
    algorithm_id: str
    access: AttackAccess
    supported_tasks: frozenset[AttackTask]
    rng: np.random.Generator
    def run(self, problem) -> PerturbationVector: ...
