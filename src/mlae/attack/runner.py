"""Describe and execute one attack with independent algorithm/problem state."""
from __future__ import annotations
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping
from time import perf_counter
import numpy as np
from .types import (AttackAccess, AttackTask, AttackSample, AttackConfig, AttackResult,
                    ModelBackend, JudgeResult, positive_integer)
from .problem import ScoreBasedBlackBoxProblem, DecisionBasedBlackBoxProblem, WhiteBoxProblem
from .query import QueryService, QueryLedger, ScoreOracle, DecisionOracle, WhiteBoxOracle
from .objectives import ClassificationObjective, RankingObjective
from .constraints import LpImageConstraint
from .registry import AttackAlgorithmRegistry

@dataclass(frozen=True)
class AttackRun:
    sample: AttackSample
    config: AttackConfig
    algorithm_id: str
    backend: ModelBackend
    algorithm_seed: int
    problem_seed: int
    options: Mapping = field(default_factory=dict)

    def __post_init__(self):
        positive_integer(self.algorithm_seed, "algorithm_seed")
        positive_integer(self.problem_seed, "problem_seed")
        object.__setattr__(self, "options", MappingProxyType(dict(self.options)))


def _build_problem(sample, config, backend, problem_rng):
    sample.validate()
    if not isinstance(problem_rng, np.random.Generator):
        raise TypeError("problem_rng must be a dedicated Generator")
    if config.untargeted and config.min_flips > int(sample.target_mask.sum()):
        raise ValueError("min_flips exceeds the selected label count")
    if np.any(sample.image < config.pixel_min) or np.any(sample.image > config.pixel_max):
        raise ValueError("clean image is outside configured pixel bounds")
    if config.access == AttackAccess.WHITE_BOX and not hasattr(backend, "differentiate"):
        raise TypeError("white-box problem requires a differentiable backend")
    objective = (RankingObjective(sample, config) if config.task == AttackTask.RANKING
                 else ClassificationObjective(sample, config))
    service = QueryService(backend, QueryLedger(config.max_queries), sample.image.shape,
                           len(sample.target_labels), config.threshold)
    problem_type, oracle_type = {
        AttackAccess.SCORE_BASED: (ScoreBasedBlackBoxProblem, ScoreOracle),
        AttackAccess.DECISION_ONLY: (DecisionBasedBlackBoxProblem, DecisionOracle),
        AttackAccess.WHITE_BOX: (WhiteBoxProblem, WhiteBoxOracle),
    }[config.access]
    problem = problem_type(sample, config, oracle_type(service), objective,
                           LpImageConstraint(config), problem_rng)
    return problem, service


def _judge(delta, service, objective, constraint, sample):
    if not constraint.feasible(delta, sample.image):
        return JudgeResult(False, False)
    feedback = service.query_for_judging(sample.image_from_delta(delta), objective.feedback_type)
    return JudgeResult(True, bool(objective.succeeded(feedback)[0]))

class AttackRunner:
    def __init__(self, registry=None, capture_first_success=False):
        self._registry = registry if registry is not None else AttackAlgorithmRegistry()
        self.capture_first_success = capture_first_success

    def run(self, run: AttackRun) -> AttackResult:
        sample, config, backend = run.sample, run.config, run.backend
        algorithm_seed, problem_seed = run.algorithm_seed, run.problem_seed
        descriptor = self._registry.get(run.algorithm_id)
        if descriptor.access != config.access or config.task not in descriptor.tasks:
            raise ValueError("algorithm access/task is incompatible with attack configuration")
        algorithm_rng = np.random.default_rng(algorithm_seed)
        problem_rng = np.random.default_rng(problem_seed)
        algorithm = self._registry.create(run.algorithm_id, run.options, algorithm_rng)
        if AttackAccess(algorithm.access) != config.access or config.task not in {
                AttackTask(task) for task in algorithm.supported_tasks}:
            raise ValueError("algorithm access/task is incompatible with attack configuration")
        if not isinstance(algorithm.rng, np.random.Generator):
            raise TypeError("algorithm must own a Generator")
        if algorithm.rng is problem_rng or algorithm.rng.bit_generator is problem_rng.bit_generator:
            raise ValueError("algorithm and problem must not share random state")
        problem, service = _build_problem(sample, config, backend, problem_rng)
        first_success = None

        def observe(images, feedback, start, end):
            nonlocal first_success
            if first_success is not None:
                return
            successful = problem.objective.succeeded(feedback)
            deltas = (images - sample.image).reshape(len(images), -1)
            feasible = problem.constraint.feasible(deltas, sample.image)
            candidates = np.flatnonzero(successful & feasible)
            if candidates.size:
                first_success = start + int(candidates[0]) + 1

        if self.capture_first_success:
            service.add_observer(observe)
        started = perf_counter()
        try:
            delta = np.asarray(algorithm.run(problem), dtype=np.float32)
        finally:
            service.remove_observer(observe)
        if delta.shape != (sample.dimension,) or not np.isfinite(delta).all():
            raise ValueError("algorithm must return a finite flattened perturbation [D]")
        judged = _judge(delta, service, problem.objective, problem.constraint, sample)
        counts = service.ledger_snapshot()
        l2, linf = problem.constraint.distances(delta)
        return AttackResult(sample.sample_id, algorithm.algorithm_id, delta,
                            judged.feasible, judged.success, counts.optimizer_queries,
                            counts.judging_queries, counts.total_queries, counts.gradient_evaluations,
                            l2, linf, perf_counter()-started, algorithm_seed, problem_seed, first_success)
