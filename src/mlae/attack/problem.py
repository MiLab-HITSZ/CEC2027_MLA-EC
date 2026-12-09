"""Single-run problem; model execution and final judging live elsewhere."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Generic
import numpy as np
from .types import OracleT, Objective, Constraint
from .types import AttackSample, AttackConfig
from .query import ScoreOracle, DecisionOracle, WhiteBoxOracle


@dataclass(frozen=True)
class AttackProblem(Generic[OracleT]):
    sample: AttackSample
    config: AttackConfig
    oracle: OracleT
    objective: Objective
    constraint: Constraint
    _rng: np.random.Generator = field(repr=False, compare=False)

    def images_from_perturbation(self, delta):
        return self.sample.image_from_delta(delta)

    @property
    def remaining_queries(self):
        return self.oracle.remaining


class ScoreBasedBlackBoxProblem(AttackProblem[ScoreOracle]):
    pass


class DecisionBasedBlackBoxProblem(AttackProblem[DecisionOracle]):
    pass


class WhiteBoxProblem(AttackProblem[WhiteBoxOracle]):
    pass
