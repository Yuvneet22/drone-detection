#!/usr/bin/env python3
"""Evaluate local detector checkpoints against a labelled COCO split."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.detection.evaluation import evaluate_checkpoint
from src.utils.config import get_config


def parse_args():
    parser = argparse.ArgumentParser(description="Compare detection models")

    # Models to compare
    parser.add_argument("--models", type=str, required=True,
                       help="Comma-separated list of models (name:weights_path)")

    # Data
    parser.add_argument("--data", type=str, required=True,
                       help="Path to dataset root")
    parser.add_argument("--split", type=str, default="test",
                       choices=["val", "test"],
                       help="Dataset split")
    parser.add_argument("--ann-file", type=str, default=None,
                       help="Annotations file")

    # Evaluation params
    parser.add_argument("--conf", type=float, default=0.001,
                       help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.6,
                       help="IoU threshold")
    parser.add_argument("--input-size", type=int, default=640,
                       help="Input image size")
    parser.add_argument("--device", type=str, default="auto",
                       choices=["auto", "cpu", "cuda", "mps"],
                       help="Device")

    # Benchmark
    parser.add_argument("--benchmark", action="store_true", default=True,
                       help="Run speed benchmark")
    parser.add_argument("--benchmark-runs", type=int, default=100,
                       help="Benchmark runs")
    parser.add_argument("--batch-size", type=int, default=1,
                       help="Batch size for benchmark")

    # Output
    parser.add_argument("--output", type=str, default="results/comparison",
                       help="Output directory")
    parser.add_argument("--format", type=str, default="all",
                       choices=["json", "csv", "html", "all"],
                       help="Output format")

    # Visualization
    parser.add_argument("--save-visualizations", action="store_true", default=False,
                       help="Save comparison visualizations")
    parser.add_argument("--num-vis", type=int, default=20,
                       help="Number of images per model")

    # Logging
    parser.add_argument("--log-level", type=str, default="INFO",
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--log-file", type=str, default=None)

    return parser.parse_args()

def main():
    args = parse_args()
    if args.batch_size != 1 or args.save_visualizations:
        print("Evaluation requires batch size 1 and supports JSON predictions; visualization is unavailable.", file=sys.stderr)
        return 2

    rows = []
    config = get_config()
    for spec in args.models.split(","):
        name, _, weights = spec.strip().partition(":")
        try:
            model = config.get_model_config(name)["registry_info"]
            result = evaluate_checkpoint(name, weights or config.project_root / model["weights"],
                                         args.data, args.split, annotation=args.ann_file,
                                         device=args.device, size=args.input_size, conf=args.conf, iou=args.iou)
            result.pop("predictions")
            rows.append({"model": name, **result})
        except Exception as exc:
            print(f"{name}: {exc}", file=sys.stderr)
            rows.append({"model": name, "error": str(exc)})

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "comparison_results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if args.format != "json":
        import pandas as pd
        table = pd.DataFrame([{key: value for key, value in row.items() if key != "evaluation"} for row in rows])
        if args.format in {"csv", "all"}:
            table.to_csv(output / "comparison_results.csv", index=False)
        if args.format in {"html", "all"}:
            table.to_html(output / "comparison_results.html", index=False, na_rep="Not evaluated")
    if args.benchmark:
        print("Use the separate inference benchmark for latency and throughput.")
    return int(any("error" in row for row in rows))


if __name__ == "__main__":
    sys.exit(main())
