"""Run bounded, one-image smoke tests for the CEC2027 black-box attacks.

These runs check that each algorithm accepts the real competition problem,
respects the query budget and image constraints, and returns a usable delta.
Attack success is reported separately; a smoke run is not a performance score.
"""
from __future__ import annotations

import argparse
import json
import socket
from pathlib import Path

from mlae.benchmarks.cec2027.algorithm_catalog import ALGORITHMS
from mlae.benchmarks.cec2027.paths import default_smoke_report_path
from mlae.benchmarks.cec2027.pool import CEC2027ProblemSet
from mlae.benchmarks.cec2027.execution.runner import run_job


def algorithm_options(name: str) -> dict:
    return {"population_size": 4} if name == "differential_evolution" else {"batch_size": 4}


def run_one(name, pool, sample_index, max_eval, *, output, run_index=1):
    return run_job(pool, name, [sample_index], max_eval, output=output,
                   run_index=run_index, algorithm_options=algorithm_options(name),
                   include_output_metrics=True)[0]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithms", nargs="+", required=True, choices=sorted(ALGORITHMS))
    parser.add_argument("--model", default="mlliw")
    parser.add_argument("--dataset", default="voc2012")
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--max-eval", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=2, help="independent runs per algorithm")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--report", type=Path)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.max_eval < 1:
        raise SystemExit("--max-eval must be positive")
    if args.repeats < 1:
        raise SystemExit("--repeats must be positive")
    if args.sample_index < 0:
        raise SystemExit("--sample-index must be nonnegative")
    tracks = {ALGORITHMS[name] for name in args.algorithms}
    if len(tracks) != 1:
        raise SystemExit("Run score-based and decision-based algorithms in separate jobs")
    track = tracks.pop()
    problem_set = CEC2027ProblemSet(track, args.model, args.dataset, device=args.device)
    if args.sample_index >= len(problem_set):
        raise SystemExit(f"sample index must be less than {len(problem_set)}")
    # Keep each smoke invocation bounded without changing the saved competition config.
    problem_set.config = dict(problem_set.config)
    problem_set.config["max_eval"] = args.max_eval
    report_path = args.report or default_smoke_report_path(socket.gethostname(), args.device)
    results = [run_one(name, problem_set, args.sample_index, args.max_eval,
                       output=report_path.parent / f"{report_path.stem}_{name}_run{repeat}.jsonl",
                       run_index=repeat)
               for name in args.algorithms for repeat in range(1, args.repeats + 1)]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = {"status": "PASS" if all(r.get("feasible", False) for r in results) else "FAIL",
              "model": args.model, "dataset": args.dataset, "track": track,
              "sample_index": args.sample_index, "device": args.device,
              "repeats": args.repeats, "results": results}
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[CEC2027 ALGO] report={report_path} status={report['status']}", flush=True)
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
