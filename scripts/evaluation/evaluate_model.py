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
    parser = argparse.ArgumentParser(description="Evaluate detection model")

    # Model
    parser.add_argument("--model", type=str, required=True,
                       choices=["yolo11n", "yolo11s", "yolo11m", "yolo11l", "yolo11x",
                                "faster_rcnn_r50", "faster_rcnn_r101",
                                "ssd_vgg16", "ssd_vgg19",
                                "retinanet_r50", "retinanet_r101"],
                       help="Model to evaluate")
    parser.add_argument("--weights", type=str, required=True,
                       help="Path to model weights")
    parser.add_argument("--device", type=str, default="auto",
                       choices=["auto", "cpu", "cuda", "mps"],
                       help="Inference device")
    parser.add_argument("--input-size", type=int, default=640,
                       help="Model input size")

    # Data
    parser.add_argument("--data", type=str, required=True,
                       help="Path to dataset root (containing val/test directories)")
    parser.add_argument("--split", type=str, default="val",
                       choices=["train", "val", "test"],
                       help="Dataset split to evaluate on")
    parser.add_argument("--ann-file", type=str, default=None,
                       help="Path to annotations file (COCO format)")

    # Evaluation parameters
    parser.add_argument("--conf", type=float, default=0.001,
                       help="Confidence threshold for evaluation")
    parser.add_argument("--iou", type=float, default=0.6,
                       help="IoU threshold for NMS")
    parser.add_argument("--max-det", type=int, default=300,
                       help="Maximum detections per image")

    # Output
    parser.add_argument("--output", type=str, default="results/evaluation",
                       help="Output directory")
    parser.add_argument("--save-predictions", action="store_true", default=False,
                       help="Save prediction JSON files")
    parser.add_argument("--save-visualizations", action="store_true", default=False,
                       help="Save visualization images")
    parser.add_argument("--num-vis", type=int, default=50,
                       help="Number of visualization images to save")

    # Performance
    parser.add_argument("--batch-size", type=int, default=1,
                       help="Batch size for evaluation")
    parser.add_argument("--benchmark", action="store_true", default=False,
                       help="Run inference benchmark")
    parser.add_argument("--benchmark-runs", type=int, default=100,
                       help="Number of benchmark runs")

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

    try:
        result = evaluate_checkpoint(args.model, args.weights, args.data, args.split,
                                     annotation=args.ann_file, device=args.device, size=args.input_size,
                                     conf=args.conf, iou=args.iou, max_det=args.max_det)
    except Exception as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 1
    output = Path(args.output) / args.model / args.split
    output.mkdir(parents=True, exist_ok=True)
    predictions = result.pop("predictions")
    if args.save_predictions:
        (output / "predictions.json").write_text(json.dumps(predictions, indent=2), encoding="utf-8")
    (output / "evaluation_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if args.benchmark:
        print("Use the separate inference benchmark for latency and throughput.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
