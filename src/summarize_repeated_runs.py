"""Aggregate repeated-seed quantum-kernel experiment metrics."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

METRICS = (
    "cv_accuracy",
    "test_accuracy",
    "balanced_accuracy",
    "f1_macro",
    "f1_weighted",
)


def aggregate_runs(run_dirs: list[Path]) -> list[dict]:
    """Return mean and sample standard deviation for each model across runs."""
    collected: dict[str, dict[str, list[float]]] = {}
    for run_dir in run_dirs:
        metrics_path = run_dir / "results" / "metrics.json"
        if not metrics_path.is_file():
            raise FileNotFoundError(f"Missing metrics file: {metrics_path}")
        rows = json.loads(metrics_path.read_text(encoding="utf-8"))
        for row in rows:
            model = row["model"]
            bucket = collected.setdefault(model, {metric: [] for metric in METRICS})
            for metric in METRICS:
                if metric in row:
                    bucket[metric].append(float(row[metric]))

    summary = []
    for model, values in sorted(collected.items()):
        item = {"model": model, "runs": max((len(v) for v in values.values()), default=0)}
        for metric, scores in values.items():
            item[f"{metric}_mean"] = statistics.mean(scores) if scores else None
            item[f"{metric}_std"] = statistics.stdev(scores) if len(scores) > 1 else 0.0 if scores else None
        summary.append(item)
    return summary


def write_summary(summary: list[dict], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    if not summary:
        raise ValueError("No model metrics were found to summarize.")
    csv_path = output_dir / "repeated_seed_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    lines = [
        "# Repeated-seed experiment summary",
        "",
        "Values are mean ± sample standard deviation across independent held-out splits.",
        "This summary is descriptive; three seeds are a limited robustness check, not external validation.",
        "",
        "| Model | Runs | CV accuracy | Test accuracy | Balanced accuracy | Macro F1 | Weighted F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        def fmt(metric: str) -> str:
            mean, std = row[f"{metric}_mean"], row[f"{metric}_std"]
            return "N/A" if mean is None else f"{mean:.4f} ± {std:.4f}"
        lines.append(
            f"| {row['model']} | {row['runs']} | {fmt('cv_accuracy')} | "
            f"{fmt('test_accuracy')} | {fmt('balanced_accuracy')} | "
            f"{fmt('f1_macro')} | {fmt('f1_weighted')} |"
        )
    (output_dir / "repeated_seed_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True, help="Run directories containing results/metrics.json")
    parser.add_argument("--output-dir", default="outputs/summary")
    args = parser.parse_args()
    summary = aggregate_runs([Path(path) for path in args.runs])
    write_summary(summary, Path(args.output_dir))
    print(f"[OK] Wrote repeated-seed summary to {Path(args.output_dir).resolve()}")


if __name__ == "__main__":
    main()
