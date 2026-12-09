"""Sequential CEC2027 jobs use the same executor as GPU and SSH workers."""
import argparse
from pathlib import Path
from mlae.benchmarks.cec2027.algorithm_catalog import ALGORITHMS, algorithms_for_track
from mlae.benchmarks.cec2027.pool import CEC2027ProblemSet
from mlae.benchmarks.cec2027.config import read_track_config
from mlae.benchmarks.cec2027.paths import output_directory
from mlae.benchmarks.cec2027.execution.runner import run_job
from mlae.benchmarks.cec2027.execution.job_state import job_stem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=["1", "2", "both"], required=True)
    parser.add_argument("--algorithms", nargs="+", choices=sorted(ALGORITHMS))
    parser.add_argument("--run-index", type=int, default=1)
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--max-eval", type=int, default=10000)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=output_directory("success_rate"))
    args = parser.parse_args()
    if min(args.samples, args.max_eval, args.run_index) < 1:
        parser.error("samples, max-eval and run-index must be positive")
    tracks = ["1", "2"] if args.track == "both" else [args.track]
    if args.algorithms and any(ALGORITHMS[name] not in tracks for name in args.algorithms):
        parser.error("requested algorithm is outside the selected track(s)")
    failed = False
    for track in tracks:
        config = read_track_config(track)
        models, datasets = args.models or config["models"], args.datasets or config["datasets"]
        names = [n for n in (args.algorithms or algorithms_for_track(track)) if ALGORITHMS[n] == track]
        for model in models:
            for dataset in datasets:
                pool = CEC2027ProblemSet(track, model, dataset, device=args.device)
                for name in names:
                    path = args.output / (job_stem(track, name, model, dataset, args.run_index) + ".jsonl")
                    records = run_job(pool, name, range(args.samples), args.max_eval,
                                      output=path, run_index=args.run_index)
                    failed |= any(r["status"] == "ERROR" for r in records)
                    print(f"{path}: {sum(r.get('success', False) for r in records)}/{len(records)} successful")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
