#!/usr/bin/env python3
"""
Inference Benchmark Script for Anti-Drone Detection System
Benchmark model inference speed across different configurations.
"""

import argparse
import sys
import time
import json
from pathlib import Path
from typing import Dict, List, Any

import torch
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from src.detection.base import ModelFactory
from src.utils.config import get_config
from src.utils.logging import setup_logging, get_logger


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark inference speed")

    parser.add_argument("--models", type=str, required=True,
                       help="Comma-separated list of models to benchmark")
    parser.add_argument("--weights", type=str, default=None,
                       help="Comma-separated weights paths (or 'default')")
    parser.add_argument("--device", type=str, default="auto",
                       choices=["auto", "cpu", "cuda", "mps"],
                       help="Device for inference")
    parser.add_argument("--input-sizes", type=str, default="640",
                       help="Comma-separated input sizes (e.g., 320,640,1280)")
    parser.add_argument("--batch-sizes", type=str, default="1",
                       help="Comma-separated batch sizes (e.g., 1,4,8)")
    parser.add_argument("--precision", type=str, default="fp32",
                       choices=["fp32", "fp16", "int8"],
                       help="Precision mode")
    parser.add_argument("--runs", type=int, default=100,
                       help="Number of benchmark runs")
    parser.add_argument("--warmup", type=int, default=10,
                       help="Number of warmup runs")
    parser.add_argument("--output", type=str, default="results/benchmark",
                       help="Output directory")
    parser.add_argument("--format", type=str, default="all",
                       choices=["json", "csv", "table", "all"],
                       help="Output format")

    parser.add_argument("--log-level", type=str, default="INFO",
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"])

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


def load_model(model_name: str, weights: str, device: torch.device, input_size: int, precision: str):
    """Load model for benchmarking."""
    model_type = determine_model_type(model_name)

    config = get_config()
    model_config = config.get_model_config(model_name)
    model_config['device'] = str(device)
    model_config['imgsz'] = input_size
    model_config['half'] = (precision == "fp16")

    detector = ModelFactory.create(model_type, model_name, model_config)

    if weights and weights != "default":
        detector.load_model(weights)
    else:
        detector.load_model()

    if hasattr(detector, 'model'):
        model = detector.model
    else:
        model = detector

    model.eval()
    model.to(device)

    if precision == "fp16" and device.type == "cuda":
        model = model.half()

    return model


def benchmark_model(model, device: torch.device, input_size: int, batch_size: int,
                   precision: str, warmup: int, runs: int) -> Dict:
    """Benchmark a single model configuration."""
    model.eval()

    # Create dummy input
    dummy = torch.randn(batch_size, 3, input_size, input_size, device=device)
    if precision == "fp16":
        dummy = dummy.half()

    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy)

    # Synchronize
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()

    # Benchmark
    times = []
    with torch.no_grad():
        for _ in range(runs):
            if device.type == "cuda":
                torch.cuda.synchronize()
            elif device.type == "mps":
                torch.mps.synchronize()

            start = time.perf_counter()
            _ = model(dummy)

            if device.type == "cuda":
                torch.cuda.synchronize()
            elif device.type == "mps":
                torch.mps.synchronize()

            times.append((time.perf_counter() - start) * 1000)

    times = np.array(times)

    # Calculate statistics
    mean_ms = float(np.mean(times))
    median_ms = float(np.median(times))
    std_ms = float(np.std(times))
    min_ms = float(np.min(times))
    max_ms = float(np.max(times))
    p50_ms = float(np.percentile(times, 50))
    p90_ms = float(np.percentile(times, 90))
    p95_ms = float(np.percentile(times, 95))
    p99_ms = float(np.percentile(times, 99))

    fps = batch_size * 1000 / mean_ms
    fps_per_image = 1000 / mean_ms

    # Memory usage
    if device.type == "cuda":
        allocated = torch.cuda.memory_allocated(device) / (1024**2)
        reserved = torch.cuda.memory_reserved(device) / (1024**2)
        max_allocated = torch.cuda.max_memory_allocated(device) / (1024**2)
    else:
        allocated = reserved = max_allocated = 0

    return {
        "mean_ms": mean_ms,
        "median_ms": median_ms,
        "std_ms": std_ms,
        "min_ms": min_ms,
        "max_ms": max_ms,
        "p50_ms": p50_ms,
        "p90_ms": p90_ms,
        "p95_ms": p95_ms,
        "p99_ms": p99_ms,
        "fps": fps,
        "fps_per_image": fps_per_image,
        "memory_allocated_mb": allocated,
        "memory_reserved_mb": reserved,
        "max_memory_allocated_mb": max_allocated,
        "batch_size": batch_size,
        "runs": runs,
    }


def get_model_info(model) -> Dict:
    """Get model parameter count and size."""
    param_count = sum(p.numel() for p in model.parameters())
    param_size = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
    total_size = param_size + buffer_size

    return {
        "parameters": param_count,
        "parameters_millions": param_count / 1e6,
        "size_mb": total_size / (1024 * 1024),
    }


def main():
    args = parse_args()

    setup_logging(level=args.log_level)
    logger = get_logger(__name__)

    # Parse arguments
    models = [m.strip() for m in args.models.split(",")]
    weights_list = [w.strip() for w in args.weights.split(",")] if args.weights else ["default"] * len(models)
    input_sizes = [int(s.strip()) for s in args.input_sizes.split(",")]
    batch_sizes = [int(s.strip()) for s in args.batch_sizes.split(",")]

    # Ensure weights list matches models
    if len(weights_list) == 1 and len(models) > 1:
        weights_list = weights_list * len(models)
    elif len(weights_list) != len(models):
        logger.error("Number of weights must match number of models or be 1")
        return 1

    device = get_device(args.device)
    logger.info(f"Using device: {device}")

    if device.type == "cuda":
        logger.info(f"GPU: {torch.cuda.get_device_name(device)}")
        logger.info(f"CUDA: {torch.version.cuda}")

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_results = []

    # Benchmark each model
    for model_name, weights in zip(models, weights_list):
        logger.info(f"\n{'='*60}")
        logger.info(f"Benchmarking {model_name}")
        logger.info(f"{'='*60}")

        for input_size in input_sizes:
            for batch_size in batch_sizes:
                if batch_size > 1 and "yolo" not in model_name.lower():
                    # Skip batch > 1 for non-YOLO models (may not support)
                    continue

                logger.info(f"  Input: {input_size}x{input_size}, Batch: {batch_size}, Precision: {args.precision}")

                try:
                    model = load_model(model_name, weights, device, input_size, args.precision)

                    # Model info
                    model_info = get_model_info(model)

                    # Benchmark
                    result = benchmark_model(
                        model, device, input_size, batch_size, args.precision,
                        args.warmup, args.runs
                    )

                    result.update({
                        "model": model_name,
                        "weights": weights,
                        "input_size": input_size,
                        "precision": args.precision,
                        "device": str(device),
                        "model_info": model_info,
                    })

                    all_results.append(result)

                    logger.info(f"    Mean: {result['mean_ms']:.1f} ms ({result['fps_per_image']:.1f} FPS)")
                    logger.info(f"    P95:  {result['p95_ms']:.1f} ms")
                    logger.info(f"    Params: {result['model_info']['parameters_millions']:.1f}M")
                    logger.info(f"    Size: {result['model_info']['size_mb']:.1f} MB")

                    # Cleanup
                    del model
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

                except Exception as e:
                    logger.error(f"    Failed: {e}")
                    all_results.append({
                        "model": model_name,
                        "weights": weights,
                        "input_size": input_size,
                        "batch_size": batch_size,
                        "precision": args.precision,
                        "error": str(e),
                    })

    # Save results
    results_path = output_dir / "benchmark_results.json"
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"\nResults saved to {results_path}")

    # Generate CSV
    if args.format in ["csv", "all"]:
        import pandas as pd
        rows = []
        for r in all_results:
            if "error" in r:
                continue
            row = {
                "Model": r["model"],
                "Weights": r["weights"],
                "Input Size": r["input_size"],
                "Batch Size": r["batch_size"],
                "Precision": r["precision"],
                "Mean (ms)": f"{r['mean_ms']:.1f}",
                "Median (ms)": f"{r['median_ms']:.1f}",
                "Std (ms)": f"{r['std_ms']:.1f}",
                "P95 (ms)": f"{r['p95_ms']:.1f}",
                "P99 (ms)": f"{r['p99_ms']:.1f}",
                "FPS": f"{r['fps_per_image']:.1f}",
                "Params (M)": f"{r['model_info']['parameters_millions']:.1f}",
                "Size (MB)": f"{r['model_info']['size_mb']:.1f}",
                "Mem Alloc (MB)": f"{r['memory_allocated_mb']:.1f}",
            }
            rows.append(row)

        df = pd.DataFrame(rows)
        csv_path = output_dir / "benchmark.csv"
        df.to_csv(csv_path, index=False)
        logger.info(f"CSV saved to {csv_path}")

    # Print summary table
    if args.format in ["table", "all"]:
        print("\n" + "=" * 120)
        print("BENCHMARK SUMMARY")
        print("=" * 120)

        # Group by model
        for model_name in models:
            model_results = [r for r in all_results if r.get("model") == model_name and "error" not in r]
            if not model_results:
                continue

            print(f"\n{model_name}:")
            print(f"  {'Input':>8} {'Batch':>6} {'Prec':>6} {'Mean(ms)':>10} {'P95(ms)':>10} {'FPS':>8} {'Params(M)':>10} {'Size(MB)':>8}")
            for r in model_results:
                print(f"  {r['input_size']:>8} {r['batch_size']:>6} {r['precision']:>6} "
                      f"{r['mean_ms']:>10.1f} {r['p95_ms']:>10.1f} {r['fps_per_image']:>8.1f} "
                      f"{r['model_info']['parameters_millions']:>10.1f} {r['model_info']['size_mb']:>8.1f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())