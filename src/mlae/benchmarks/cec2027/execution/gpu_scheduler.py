"""CEC2027 full attack matrix: two independent runs, dynamically assigned to idle GPUs.

Each job owns one GPU and evaluates one algorithm/model/dataset/run combination.
Results are append-only JSONL, resumable after interruption. Launch from repository root:
  python -m mlae.benchmarks.cec2027.execution.gpu_scheduler --dry-run
  python -m mlae.benchmarks.cec2027.execution.gpu_scheduler
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from mlae.benchmarks.cec2027.pool import CEC2027ProblemSet
from mlae.benchmarks.cec2027.execution.runner import run_job
from mlae.benchmarks.cec2027.algorithm_catalog import ALGORITHMS
from mlae.benchmarks.cec2027.execution.job_state import (
    DEFAULT_OUTPUT,
    JobLedger,
    build_jobs,
    is_job_complete,
    job_stem,
)

MODULE = "mlae.benchmarks.cec2027.execution.gpu_scheduler"


def gpu_status():
    """Physical GPU index, MiB free, and utilization; never reserve a busy GPU."""
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.total,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True, timeout=15,
    )
    status = []
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        index, total, used, utilization = [int(part.strip()) for part in line.split(",")]
        status.append({"index": index, "free_mb": total - used,
                       "used_mb": used, "util": utilization})
    return status


def worker(args):
    track = ALGORITHMS[args.algorithm]
    if args.track != track:
        raise ValueError(f"{args.algorithm} requires track {track}")
    pool = CEC2027ProblemSet(track, args.model, args.dataset, device=args.device)
    records_path = args.output / (job_stem(track, args.algorithm, args.model, args.dataset, args.run_index) + ".jsonl")
    records = run_job(pool, args.algorithm, range(args.samples), args.max_eval,
                      output=records_path, run_index=args.run_index)
    print(f"[DONE] {records_path}: {len(records)} samples", flush=True)
    return 1 if any(r["status"] == "ERROR" for r in records) else 0


def scheduler(args):
    jobs = build_jobs(args)
    args.output.mkdir(parents=True, exist_ok=True)
    pending = [
        job for job in jobs
        if not is_job_complete(job, args.output, args.samples, args.max_eval)
    ]
    for job in jobs:
        if job not in pending:
            print(f"[SKIP] {job_stem(*job)}: already complete", flush=True)
    ledger = JobLedger(pending)
    print(f"[PLAN] {len(jobs)} jobs, {len(ledger.pending_jobs())} pending; "
          f"{args.samples} images/job, {args.max_eval} queries/image", flush=True)
    if args.dry_run:
        for gpu in gpu_status():
            print(f"[GPU] {gpu}", flush=True)
        for job in ledger.pending_jobs():
            print(f"[JOB] {job_stem(*job)}", flush=True)
        return 0
    if not ledger.pending_jobs():
        return 0

    active = {}
    try:
        while ledger.pending_jobs() or active:
            # Reap finished jobs before computing available GPUs.
            for gpu_index, (process, log_stream, job) in list(active.items()):
                rc = process.poll()
                if rc is None:
                    continue
                log_stream.close()
                active.pop(gpu_index)
                stem = job_stem(*job)
                print(f"[EXIT] {stem} GPU={gpu_index} code={rc}", flush=True)
                ledger.finish(
                    job,
                    success=(rc == 0),
                    error=None if rc == 0 else f"worker exited with code {rc}",
                )
            if not ledger.pending_jobs():
                if active:
                    time.sleep(args.poll_seconds)
                continue
            try:
                available = gpu_status()
            except (OSError, subprocess.SubprocessError, ValueError) as error:
                if not active:
                    raise RuntimeError(f"Cannot inspect GPUs: {error}") from error
                print(f"[GPU] query failed: {error}", flush=True)
                time.sleep(args.poll_seconds)
                continue
            candidates = sorted(
                (gpu for gpu in available
                 if gpu["index"] not in active
                 and (args.gpus is None or gpu["index"] in args.gpus)
                 and gpu["free_mb"] >= args.min_free_mb
                 and gpu["util"] <= args.max_util),
                key=lambda gpu: (-gpu["free_mb"], gpu["util"], gpu["index"]),
            )
            for gpu in candidates:
                if not ledger.pending_jobs() or len(active) >= args.max_workers:
                    break
                job = ledger.pending_jobs()[0]
                track, name, model, dataset, repeat = job
                stem = job_stem(*job)
                command = [
                    sys.executable, "-m", MODULE, "--worker", "--track", track,
                    "--algorithm", name, "--model", model, "--dataset", dataset,
                    "--run-index", str(repeat), "--samples", str(args.samples),
                    "--max-eval", str(args.max_eval), "--device", "cuda:0",
                    "--output", str(args.output),
                ]
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = str(gpu["index"])
                # A distinct subprocess owns the model and GPU; log files are per job.
                log_stream = (args.output / f"{stem}.log").open("a", encoding="utf-8")
                ledger.start(job, worker=f"cuda:{gpu['index']}")
                try:
                    process = subprocess.Popen(command, env=env,
                                               stdout=log_stream, stderr=subprocess.STDOUT)
                except Exception as error:
                    log_stream.close()
                    ledger.finish(job, success=False, error=repr(error))
                    raise
                active[gpu["index"]] = (process, log_stream, job)
                print(f"[START] {stem} physical_GPU={gpu['index']} "
                      f"free={gpu['free_mb']}MiB util={gpu['util']}%", flush=True)
            if ledger.pending_jobs() or active:
                time.sleep(args.poll_seconds)
    except KeyboardInterrupt:
        print("[STOP] Interrupt received; terminating child jobs", flush=True)
        for process, _, _ in active.values():
            process.terminate()
        for process, stream, _ in active.values():
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            stream.close()
        return 130
    failures = ledger.failed_jobs()
    print(f"[SUMMARY] jobs={len(jobs)} failed={len(failures)} output={args.output}",
          flush=True)
    return 1 if failures else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithms", nargs="+", choices=sorted(ALGORITHMS),
                        default=list(ALGORITHMS))
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--max-eval", type=int, default=10000)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--gpus", type=int, nargs="+", help="optional physical GPU allowlist")
    parser.add_argument("--min-free-mb", type=int, default=10000)
    parser.add_argument("--max-util", type=int, default=20)
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--poll-seconds", type=float, default=15)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--algorithm", choices=sorted(ALGORITHMS), help=argparse.SUPPRESS)
    parser.add_argument("--track", choices=["1", "2"], help=argparse.SUPPRESS)
    parser.add_argument("--model", help=argparse.SUPPRESS)
    parser.add_argument("--dataset", help=argparse.SUPPRESS)
    parser.add_argument("--run-index", type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument("--device", default="cuda:0", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.repeats, args.samples, args.max_eval, args.max_workers) < 1:
        parser.error("repeats, samples, max-eval and max-workers must be positive")
    if args.poll_seconds <= 0 or args.min_free_mb < 0 or not 0 <= args.max_util <= 100:
        parser.error("invalid GPU scheduling thresholds")
    if args.worker:
        if not (args.algorithm and args.track and args.model and args.dataset):
            parser.error("worker requires algorithm, track, model and dataset")
        return worker(args)
    return scheduler(args)


if __name__ == "__main__":
    raise SystemExit(main())
