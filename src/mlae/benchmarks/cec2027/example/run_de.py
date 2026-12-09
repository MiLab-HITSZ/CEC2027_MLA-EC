"""Run DE/rand/1/bin on either CEC2027 Track using the public attack API."""
from __future__ import annotations

import argparse
import json

from mlae.algorithms.differential_evolution import DifferentialEvolution
from mlae.attack import AttackAccess, AttackAlgorithmRegistry, AttackRun, AttackRunner, AttackTask
from mlae.benchmarks.cec2027.config import read_track_config
from mlae.benchmarks.cec2027.pool import CEC2027ProblemSet


class DecisionDifferentialEvolution(DifferentialEvolution):
    """Reuse DE with the platform's label-only oracle and classification objective."""

    algorithm_id = "cec2027_example_decision_de"
    access = AttackAccess.DECISION_ONLY
    supported_tasks = frozenset({AttackTask.CLASSIFICATION})


def main():
    config = read_track_config("1")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=("1", "2", "both"), default="both")
    parser.add_argument("--model", choices=config["models"], default="mlliw")
    parser.add_argument("--dataset", choices=config["datasets"], default="voc2012")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--max-eval", type=int, default=32, help="Optimizer queries per sample")
    parser.add_argument("--population-size", type=int, default=8)
    parser.add_argument("--mutation", type=float, default=0.5)
    parser.add_argument("--crossover", type=float, default=0.9)
    parser.add_argument("--algorithm-seed", type=int, default=2027, help="Base seed plus sample index")
    parser.add_argument("--problem-seed", type=int, default=1234, help="Base seed plus sample index")
    args = parser.parse_args()
    if not 0 <= args.start_index < args.start_index + args.samples <= config["samples"]:
        parser.error("the requested sample range must be inside the fixed pool")
    if not 4 <= args.population_size < args.max_eval <= config["max_eval"]:
        parser.error("require 4 <= population-size < max-eval <= the Track query budget")
    if not 0 < args.mutation <= 2 or not 0 <= args.crossover <= 1:
        parser.error("mutation must be in (0, 2] and crossover must be in [0, 1]")
    if min(args.algorithm_seed, args.problem_seed) < 0:
        parser.error("seeds must be nonnegative")

    registry = AttackAlgorithmRegistry()
    score_de = registry.get(DifferentialEvolution.algorithm_id)
    runner = AttackRunner(registry)
    options = {
        "population_size": args.population_size,
        "mutation": args.mutation,
        "crossover": args.crossover,
    }
    algorithms = {"1": score_de.id, "2": DecisionDifferentialEvolution.algorithm_id}
    tracks = ("1", "2") if args.track == "both" else (args.track,)
    for track in tracks:
        pool = CEC2027ProblemSet(track, args.model, args.dataset, device=args.device)
        backend = pool.backend()
        attack_config = pool.attack_config(max_queries=args.max_eval)
        for index in range(args.start_index, args.start_index + args.samples):
            request = AttackRun(
                sample=pool.create_sample(index),
                config=attack_config,
                algorithm_id=algorithms[track],
                backend=backend,
                algorithm_seed=args.algorithm_seed + index,
                problem_seed=args.problem_seed + index,
                options=options,
            )
            result = runner.run(request)
            print(json.dumps({
                "track": track,
                "sample_id": result.sample_id,
                "algorithm_id": result.algorithm_id,
                "algorithm_seed": result.algorithm_seed,
                "problem_seed": result.problem_seed,
                "success": result.success,
                "feasible": result.feasible,
                "optimizer_queries": result.optimizer_queries,
                "judging_queries": result.judging_queries,
                "total_queries": result.total_queries,
                "l2_distance": result.l2_distance,
                "linf_distance": result.linf_distance,
            }), flush=True)
        # Release this Track's model before constructing the next one.
        del pool, backend, request


if __name__ == "__main__":
    main()
