"""Aggregate per-combination CEC2027 sequential-run summaries.

The input files are the existing JSON summaries written by execution.runner.
This tool only creates the aggregate CSV and Markdown report; it does not
modify the per-run JSONL or summary files.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from mlae.benchmarks.cec2027.paths import output_directory


FIELDS = (
    "track",
    "algorithm",
    "model",
    "dataset",
    "samples_completed",
    "samples_requested",
    "successes",
    "success_rate",
    "success_rate_so_far",
    "status_counts",
    "max_eval",
    "device",
)


def read_summaries(input_dir: Path) -> list[dict]:
    rows = []
    for path in sorted(input_dir.glob("track*.json")):
        if path.name.endswith((".tmp", ".manifest.json")):
            continue
        try:
            summary = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        rows.append(
            {
                "track": summary.get("track"),
                "algorithm": summary.get("algorithm"),
                "model": summary.get("model"),
                "dataset": summary.get("dataset"),
                "samples_completed": int(summary.get("samples_completed", 0)),
                "samples_requested": int(summary.get("samples_requested", 200)),
                "successes": int(summary.get("successes", 0)),
                "success_rate": summary.get("success_rate"),
                "success_rate_so_far": summary.get("success_rate_so_far", 0.0),
                "status_counts": json.dumps(
                    summary.get("status_counts", {}), ensure_ascii=False
                ),
                "max_eval": summary.get("max_eval"),
                "device": summary.get("device"),
            }
        )
    return rows


def write_reports(rows: list[dict], output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "success_rates.csv"
    markdown_path = output_dir / "success_rates.md"

    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    total_done = sum(row["samples_completed"] for row in rows)
    total_requested = sum(row["samples_requested"] for row in rows)
    lines = [
        "# CEC2027 攻击成功率",
        "",
        (
            f"完成样本：{total_done}/{total_requested}；组合数：{len(rows)}。"
            "成功率只在所有请求样本完成后写入 success_rate；"
            "运行中可查看 success_rate_so_far。"
        ),
        "",
        "| Track | 算法 | 模型 | 数据集 | 样本进度 | 成功数 | 当前成功率 | 完成成功率 |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        current = float(row["success_rate_so_far"] or 0.0)
        final = row["success_rate"]
        final_text = f"{float(final):.2%}" if final is not None else "进行中"
        lines.append(
            f"| {row['track']} | {row['algorithm']} | {row['model']} | "
            f"{row['dataset']} | {row['samples_completed']}/"
            f"{row['samples_requested']} | {row['successes']} | "
            f"{current:.2%} | {final_text} |"
        )
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, markdown_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=output_directory("success_rate"),
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    rows = read_summaries(args.input)
    output_dir = args.output or args.input
    csv_path, markdown_path = write_reports(rows, output_dir)
    total_done = sum(row["samples_completed"] for row in rows)
    total_requested = sum(row["samples_requested"] for row in rows)
    print(
        f"aggregated {len(rows)} combinations, "
        f"{total_done}/{total_requested} samples; "
        f"reports={csv_path}, {markdown_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
