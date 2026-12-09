"""One public attack API; algorithms receive only the Problem capability view."""
from .types import (AttackAccess, AttackTask, PerturbationNorm, FeedbackType,
                    AttackSample, AttackConfig, AttackResult, ScoreFeedback, DecisionFeedback,
                    OracleFeedback, JudgeResult, AttackAlgorithm, AttackOracle,
                    ModelBackend, Objective, Constraint)
from .problem import AttackProblem, ScoreBasedBlackBoxProblem, DecisionBasedBlackBoxProblem, WhiteBoxProblem
from .query import QueryLedger, QueryBudgetExceeded, ScoreOracle, DecisionOracle, WhiteBoxOracle
from .runner import AttackRun, AttackRunner
from .experiments import ExperimentRunner, ExperimentSummary, RunFailure
from .registry import AttackAlgorithmRegistry, AttackAlgorithmDescriptor
from .targets import make_sample, TargetSpec
