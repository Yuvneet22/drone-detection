#!/usr/bin/env python3
"""
Model Comparison Script for Anti-Drone Detection System
Compare multiple models and generate comprehensive comparison report.
"""

import argparse
import sys
import json
import time
from pathlib import Path
from typing import Dict, List, Any

import torch
import numpy as np
import pandas as pd

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from src.detection.base import ModelFactory
from src.utils.config import get_config
from src.utils.logging import setup_logging, get_logger


def parse_args():
    parser = argparse.ArgumentParser(description="Compare detection models")

    # Models to compare
    parser.add_argument("--models", type=str, required=True,
                       help="Comma-separated list of models (name:weights_path)")
    parser.add_argument("--model-config", type=str, default=None,
                       help="JSON file with model configurations")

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


def get_device(device_arg: str) -> torch.device:
    """Get torch device."""
    if device_arg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_arg)


def determine_model_type(model_name: str) -> str:
    """Determine model type from name."""
    name = model_name.lower()
    if name.startswith("yolo"):
        return "yolo"
    elif name.startswith("faster_rcnn"):
        return "faster_rcnn"
    elif name.startswith("ssd"):
        return "ssd"
    elif name.startswith("retinanet"):
        return "retinanet"
    return "yolo"


def parse_models(models_str: str) -> List[Dict[str, str]]:
    """Parse model specifications."""
    models = []
    for spec in models_str.split(","):
        spec = spec.strip()
        if ":" in spec:
            name, weights = spec.split(":", 1)
            models.append({"name": name.strip(), "weights": weights.strip()})
        else:
            models.append({"name": spec, "weights": ""})
    return models


def load_model(model_info: Dict, device: torch.device, input_size: int, conf: float, iou: float):
    """Load a model for evaluation."""
    name = model_info["name"]
    weights = model_info["weights"]

    model_type = determine_model_type(name)

    config = get_config()
    model_config = config.get_model_config(name)
    model_config['conf_thres'] = conf
    model_config['iou_thres'] = iou
    model_config['device'] = str(device)
    model_config['imgsz'] = input_size

    detector = ModelFactory.create(model_type, name, model_config)

    if weights:
        detector.load_model(weights)
    else:
        detector.load_model()

    if hasattr(detector, 'model'):
        model = detector.model
    else:
        model = detector

    model.eval()
    model.to(device)

    return model, detector


def run_coco_evaluation(model, data_loader, device, conf_thres: float, iou_thres: float) -> Dict:
    """Run COCO evaluation."""
    from pycocotools.cocoeval import COCOeval
    from pycocotools.coco import COCO

    model.eval()

    coco_gt = data_loader.dataset.coco
    results = []

    with torch.no_grad():
        for images, targets, _ in data_loader:
            images = [img.to(device) for img in images]

            outputs = model(images)

            for target, output in zip(targets, outputs):
                image_id = target["image_id"].item()

                boxes = output["boxes"].cpu().numpy()
                scores = output["scores"].cpu().numpy()
                labels = output["labels"].cpu().numpy()

                for box, score, label in zip(boxes, scores, labels):
                    if score < conf_thres:
                        continue
                    x1, y1, x2, y2 = box
                    w, h = x2 - x1, y2 - y1
                    results.append({
                        "image_id": image_id,
                        "category_id": int(label),
                        "bbox": [float(x1), float(y1), float(w), float(h)],
                        "score": float(score),
                    })

    if results:
        coco_dt = coco_gt.loadRes(results)
        coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
        coco_eval.params.iouThrs = np.linspace(0.5, 0.95, 10)
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

        return {
            "mAP": coco_eval.stats[0],
            "mAP50": coco_eval.stats[1],
            "mAP75": coco_eval.stats[2],
            "mAP_small": coco_eval.stats[3],
            "mAP_medium": coco_eval.stats[4],
            "mAP_large": coco_eval.stats[5],
            "AR1": coco_eval.stats[6],
            "AR10": coco_eval.stats[7],
            "AR100": coco_eval.stats[8],
            "AR_small": coco_eval.stats[9],
            "AR_medium": coco_eval.stats[10],
            "AR_large": coco_eval.stats[11],
        }
    else:
        return {k: 0.0 for k in ["mAP", "mAP50", "mAP75", "mAP_small", "mAP_medium", "mAP_large",
                                 "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large"]}


def run_benchmark(model, device, input_size: int, batch_size: int, runs: int = 100) -> Dict:
    """Run inference benchmark."""
    model.eval()

    dummy = torch.randn(batch_size, 3, input_size, input_size, device=device)

    # Warmup
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy)

    if device.type == "cuda":
        torch.cuda.synchronize()

    times = []
    with torch.no_grad():
        for _ in range(runs):
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            _ = model(dummy)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)

    times = np.array(times)

    return {
        "batch_size": batch_size,
        "mean_ms": float(np.mean(times)),
        "median_ms": float(np.median(times)),
        "std_ms": float(np.std(times)),
        "min_ms": float(np.min(times)),
        "max_ms": float(np.max(times)),
        "p50_ms": float(np.percentile(times, 50)),
        "p90_ms": float(np.percentile(times, 90)),
        "p95_ms": float(np.percentile(times, 95)),
        "p99_ms": float(np.percentile(times, 99)),
        "fps": float(batch_size * 1000 / np.mean(times)),
        "fps_per_image": float(1000 / np.mean(times)),
        "runs": runs,
    }


def get_model_size(model) -> Dict:
    """Get model size information."""
    param_count = sum(p.numel() for p in model.parameters())
    param_size = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
    total_size = param_size + buffer_size

    return {
        "parameters": param_count,
        "parameters_millions": param_count / 1e6,
        "size_mb": total_size / (1024 * 1024),
    }


def get_model_info(model, model_name: str) -> Dict:
    """Get model architecture info."""
    info = {"name": model_name}

    # Try to get backbone info
    if hasattr(model, 'backbone'):
        info["has_backbone"] = True
        if hasattr(model.backbone, 'body'):
            info["backbone"] = model.backbone.body.__class__.__name__

    # Head info
    if hasattr(model, 'head'):
        info["head"] = model.head.__class__.__name__
    elif hasattr(model, 'roi_heads'):
        info["head"] = "RoIHeads"
    elif hasattr(model, 'box_head'):
        info["head"] = "BoxHead"

    return info


def create_comparison_table(results: List[Dict]) -> pd.DataFrame:
    """Create comparison DataFrame."""
    rows = []
    for r in results:
        row = {
            "Model": r["model_name"],
            "Weights": r.get("weights", "default"),
            "mAP@0.5:0.95": f"{r['metrics']['mAP']:.4f}",
            "mAP@0.5": f"{r['metrics']['mAP50']:.4f}",
            "mAP@0.75": f"{r['metrics']['mAP75']:.4f}",
            "mAP_small": f"{r['metrics']['mAP_small']:.4f}",
            "mAP_medium": f"{r['metrics']['mAP_medium']:.4f}",
            "mAP_large": f"{r['metrics']['mAP_large']:.4f}",
            "AR@100": f"{r['metrics']['AR100']:.4f}",
            "Params (M)": f"{r['model_info']['parameters_millions']:.1f}",
            "Size (MB)": f"{r['model_info']['size_mb']:.1f}",
        }

        if "benchmark" in r:
            b = r["benchmark"]
            row["Inference (ms)"] = f"{b['mean_ms']:.1f}"
            row["FPS"] = f"{b['fps_per_image']:.1f}"
            row["P95 (ms)"] = f"{b['p95_ms']:.1f}"

        rows.append(row)

    return pd.DataFrame(rows)


def generate_html_report(results: List[Dict], output_path: Path):
    """Generate HTML comparison report."""
    df = create_comparison_table(results)

    html = f"""
<!DOCTYPE html>
<html>
<head>
    <title>Model Comparison Report</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 40px; background: #f5f5f5; }}
        .container {{ max-width: 1200px; margin: 0 auto; background: white; padding: 30px; border-radius: 8px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }}
        h1 {{ color: #2c3e50; border-bottom: 3px solid #3498db; padding-bottom: 10px; }}
        h2 {{ color: #34495e; margin-top: 30px; }}
        table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
        th, td {{ padding: 12px; text-align: center; border: 1px solid #ddd; }}
        th {{ background: #3498db; color: white; font-weight: bold; }}
        tr:nth-child(even) {{ background: #f8f9fa; }}
        tr:hover {{ background: #e8f4fd; }}
        .best {{ background: #d4edda !important; font-weight: bold; }}
        .metric-card {{ display: inline-block; background: white; padding: 20px; margin: 10px; border-radius: 8px; box-shadow: 0 2px 5px rgba(0,0,0,0.1); min-width: 150px; text-align: center; }}
        .metric-value {{ font-size: 2em; font-weight: bold; color: #3498db; }}
        .metric-label {{ color: #7f8c8d; font-size: 0.9em; }}
        .footer {{ margin-top: 40px; padding-top: 20px; border-top: 1px solid #eee; color: #7f8c8d; font-size: 0.9em; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>🚁 Drone Detection Model Comparison</h1>
        <p>Generated on {time.strftime('%Y-%m-%d %H:%M:%S')}</p>

        <h2>📊 Performance Metrics</h2>
        {df.to_html(index=False, classes='comparison-table', escape=False)}

        <h2>📈 Key Metrics Summary</h2>
        <div style="text-align: center;">
"""

    # Find best models
    best_map = max(results, key=lambda x: x['metrics']['mAP'])
    best_map50 = max(results, key=lambda x: x['metrics']['mAP50'])
    best_fps = max(results, key=lambda x: x.get('benchmark', {}).get('fps_per_image', 0)) if any('benchmark' in r for r in results) else None
    smallest = min(results, key=lambda x: x['model_info']['size_mb'])

    html += f"""
            <div class="metric-card">
                <div class="metric-value">{best_map['metrics']['mAP']:.4f}</div>
                <div class="metric-label">Best mAP@0.5:0.95<br>{best_map['model_name']}</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{best_map50['metrics']['mAP50']:.4f}</div>
                <div class="metric-label">Best mAP@0.5<br>{best_map50['model_name']}</div>
            </div>
"""

    if best_fps:
        html += f"""
            <div class="metric-card">
                <div class="metric-value">{best_fps['benchmark']['fps_per_image']:.1f}</div>
                <div class="metric-label">Highest FPS<br>{best_fps['model_name']}</div>
            </div>
"""

    html += f"""
            <div class="metric-card">
                <div class="metric-value">{smallest['model_info']['size_mb']:.1f} MB</div>
                <div class="metric-label">Smallest Model<br>{smallest['model_name']}</div>
            </div>
        </div>

        <div class="footer">
            <p>Anti-Drone Detection System | High Altitude Performance Optimisation and Robust Design of Anti-Drone System</p>
            <p>Panipat Institute of Engineering & Technology</p>
        </div>
    </div>
</body>
</html>
"""

    with open(output_path, 'w') as f:
        f.write(html)


def main():
    args = parse_args()

    # Setup logging
    setup_logging(log_file=args.log_file, level=args.log_level)
    logger = get_logger(__name__)

    # Device
    device = get_device(args.device)
    logger.info(f"Using device: {device}")

    # Parse models
    models = parse_models(args.models)
    logger.info(f"Comparing {len(models)} models: {[m['name'] for m in models]}")

    # Data
    data_root = Path(args.data)

    if args.ann_file:
        ann_file = args.ann_file
    else:
        ann_file = data_root / args.split / "annotations.json"
        if not ann_file.exists():
            ann_file = data_root / "annotations" / f"{args.split}.json"

    if not ann_file.exists():
        logger.error(f"Annotations not found: {ann_file}")
        return 1

    # Output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Import dataset class
    from scripts.evaluation.evaluate_model import DroneDataset, get_val_transforms, collate_fn

    # Load dataset once
    logger.info("Loading dataset...")
    val_transforms = get_val_transforms(args.input_size)
    val_dataset = DroneDataset(data_root / args.split, ann_file, val_transforms)
    logger.info(f"Dataset size: {len(val_dataset)}")

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    # Results storage
    all_results = []

    # Evaluate each model
    for model_info in models:
        name = model_info["name"]
        weights = model_info["weights"]

        logger.info(f"\n{'='*50}")
        logger.info(f"Evaluating {name}")
        logger.info(f"{'='*50}")

        try:
            model, detector = load_model(model_info, device, args.input_size, args.conf, args.iou)

            # Model info
            model_info_dict = get_model_info(model, name)
            model_info_dict.update(get_model_size(model))

            # COCO Evaluation
            metrics = run_coco_evaluation(model, val_loader, device, args.conf, args.iou)

            # Benchmark
            benchmark = {}
            if args.benchmark:
                benchmark = run_benchmark(model, device, args.input_size, args.batch_size, args.benchmark_runs)

            result = {
                "model_name": name,
                "weights": weights or "default",
                "model_info": model_info_dict,
                "metrics": metrics,
                "benchmark": benchmark,
            }

            all_results.append(result)

            logger.info(f"  mAP@0.5:0.95: {metrics['mAP']:.4f}")
            logger.info(f"  mAP@0.5:      {metrics['mAP50']:.4f}")
            if benchmark:
                logger.info(f"  Inference:    {benchmark['mean_ms']:.1f} ms ({benchmark['fps_per_image']:.1f} FPS)")

            # Clear GPU memory
            del model, detector
            if device.type == "cuda":
                torch.cuda.empty_cache()

        except Exception as e:
            logger.error(f"Failed to evaluate {name}: {e}")
            all_results.append({
                "model_name": name,
                "weights": weights or "default",
                "error": str(e),
            })

    # Save results
    results_path = output_dir / "comparison_results.json"
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"Results saved to {results_path}")

    # Generate outputs
    successful_results = [r for r in all_results if "error" not in r]

    if args.format in ["csv", "all"] and successful_results:
        df = create_comparison_table(successful_results)
        csv_path = output_dir / "comparison.csv"
        df.to_csv(csv_path, index=False)
        logger.info(f"CSV saved to {csv_path}")

    if args.format in ["html", "all"] and successful_results:
        html_path = output_dir / "comparison.html"
        generate_html_report(successful_results, html_path)
        logger.info(f"HTML report saved to {html_path}")

    # Print summary table
    if successful_results:
        df = create_comparison_table(successful_results)
        print("\n" + "=" * 100)
        print("MODEL COMPARISON SUMMARY")
        print("=" * 100)
        print(df.to_string(index=False))
        print("=" * 100)

        # Best model summary
        print("\n🏆 BEST MODELS:")
        best_map = max(successful_results, key=lambda x: x['metrics']['mAP'])
        print(f"  Best mAP@0.5:0.95: {best_map['model_name']} ({best_map['metrics']['mAP']:.4f})")

        best_map50 = max(successful_results, key=lambda x: x['metrics']['mAP50'])
        print(f"  Best mAP@0.5:      {best_map50['model_name']} ({best_map50['metrics']['mAP50']:.4f})")

        if args.benchmark:
            best_fps = max(successful_results, key=lambda x: x.get('benchmark', {}).get('fps_per_image', 0))
            print(f"  Fastest (FPS):       {best_fps['model_name']} ({best_fps['benchmark']['fps_per_image']:.1f} FPS)")

        smallest = min(successful_results, key=lambda x: x['model_info']['size_mb'])
        print(f"  Smallest:            {smallest['model_name']} ({smallest['model_info']['size_mb']:.1f} MB)")

    return 0


if __name__ == "__main__":
    sys.exit(main())