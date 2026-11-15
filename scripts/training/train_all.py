#!/usr/bin/env python3
"""
Train All Models Script for Anti-Drone Detection System
Sequentially trains YOLO, Faster R-CNN, SSD, and RetinaNet models.
"""

import argparse
import sys
import subprocess
import time
from pathlib import Path
from typing import List, Dict, Any

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from src.utils.logging import setup_logging, get_logger


def parse_args():
    parser = argparse.ArgumentParser(description="Train all detection models sequentially")

    # Dataset
    parser.add_argument("--dataset", type=str, default="visdrone",
                       choices=["visdrone", "uavdt", "anti_uav", "combined", "custom"],
                       help="Dataset to use for training")
    parser.add_argument("--data-root", type=str, default="data/datasets",
                       help="Root directory for datasets")

    # Models to train
    parser.add_argument("--models", type=str, default="yolo11n,yolo11s,faster_rcnn_r50,ssd_vgg16,retinanet_r50",
                       help="Comma-separated list of models to train")

    # Training parameters
    parser.add_argument("--epochs", type=int, default=100,
                       help="Number of epochs per model")
    parser.add_argument("--batch-size", type=int, default=None,
                       help="Batch size (None = model default)")
    parser.add_argument("--gpus", type=str, default="0",
                       help="GPU IDs to use (comma-separated)")

    # Common training args
    parser.add_argument("--lr", type=float, default=None,
                       help="Learning rate (None = model default)")
    parser.add_argument("--imgsz", type=int, default=640,
                       help="Input image size")
    parser.add_argument("--device", type=str, default="auto",
                       choices=["auto", "cpu", "cuda"],
                       help="Device")
    parser.add_argument("--mixed-precision", action="store_true", default=True,
                       help="Use mixed precision")
    parser.add_argument("--wandb", action="store_true", default=False,
                       help="Use Weights & Biases")
    parser.add_argument("--wandb-project", type=str, default="drone-detection",
                       help="W&B project name")

    # Output
    parser.add_argument("--project", type=str, default="drone_detection",
                       help="Project name for outputs")
    parser.add_argument("--log-dir", type=str, default="runs/train",
                       help="Log directory")

    # Control
    parser.add_argument("--skip-trained", action="store_true", default=True,
                       help="Skip models that already have best.pt")
    parser.add_argument("--continue-on-error", action="store_true", default=False,
                       help="Continue training other models if one fails")
    parser.add_argument("--dry-run", action="store_true", default=False,
                       help="Print commands without executing")

    # Logging
    parser.add_argument("--log-level", type=str, default="INFO",
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    return parser.parse_args()


MODEL_CONFIGS = {
    "yolo11n": {"script": "train_yolo.py", "type": "yolo", "default_batch": 16, "default_lr": 0.01},
    "yolo11s": {"script": "train_yolo.py", "type": "yolo", "default_batch": 16, "default_lr": 0.01},
    "yolo11m": {"script": "train_yolo.py", "type": "yolo", "default_batch": 8, "default_lr": 0.01},
    "yolo11l": {"script": "train_yolo.py", "type": "yolo", "default_batch": 4, "default_lr": 0.01},
    "yolo11x": {"script": "train_yolo.py", "type": "yolo", "default_batch": 4, "default_lr": 0.01},
    "faster_rcnn_r50": {"script": "train_faster_rcnn.py", "type": "faster_rcnn", "default_batch": 4, "default_lr": 0.005},
    "faster_rcnn_r101": {"script": "train_faster_rcnn.py", "type": "faster_rcnn", "default_batch": 2, "default_lr": 0.005},
    "ssd_vgg16": {"script": "train_ssd.py", "type": "ssd", "default_batch": 8, "default_lr": 0.001},
    "ssd_vgg19": {"script": "train_ssd.py", "type": "ssd", "default_batch": 8, "default_lr": 0.001},
    "retinanet_r50": {"script": "train_retinanet.py", "type": "retinanet", "default_batch": 8, "default_lr": 0.005},
    "retinanet_r101": {"script": "train_retinanet.py", "type": "retinanet", "default_batch": 4, "default_lr": 0.005},
}

DATASET_PATHS = {
    "visdrone": "visdrone",
    "uavdt": "uavdt",
    "anti_uav": "anti_uav",
    "combined": "combined",
    "custom": "custom",
}


def get_dataset_path(data_root: str, dataset: str) -> Path:
    """Get dataset path with annotations."""
    base = Path(data_root) / DATASET_PATHS.get(dataset, dataset)

    # Check for annotations
    for ann_path in [
        base / "train" / "annotations.json",
        base / "annotations" / "train.json",
    ]:
        if ann_path.exists():
            return base

    return base


def check_model_trained(log_dir: str, project: str, model: str) -> bool:
    """Check if model already has best weights."""
    best_path = Path(log_dir) / project / model / "weights" / "best.pth"
    return best_path.exists()


def build_train_command(
    model: str,
    config: Dict[str, Any],
    dataset_path: Path,
    args,
) -> List[str]:
    """Build training command for a model."""
    script = config["script"]
    model_type = config["type"]

    # Base command
    cmd = [
        sys.executable,
        f"scripts/training/{script}",
        "--data", str(dataset_path),
    ]

    # Model-specific args
    if model_type == "yolo":
        cmd.extend(["--model", model])
    elif model_type == "faster_rcnn":
        if "r101" in model:
            cmd.extend(["--backbone", "resnet101"])
        else:
            cmd.extend(["--backbone", "resnet50"])
    elif model_type == "ssd":
        if "vgg19" in model:
            cmd.extend(["--backbone", "vgg19"])
        else:
            cmd.extend(["--backbone", "vgg16"])
    elif model_type == "retinanet":
        if "r101" in model:
            cmd.extend(["--backbone", "resnet101"])
        else:
            cmd.extend(["--backbone", "resnet50"])
        cmd.extend(["--focal-alpha", "0.25", "--focal-gamma", "2.0"])

    # Common args
    cmd.extend([
        "--epochs", str(args.epochs),
        "--device", args.device,
        "--project", args.project,
        "--log-dir", args.log_dir,
        "--name", model,
    ])

    # Batch size
    batch_size = args.batch_size or config["default_batch"]
    cmd.extend(["--batch-size", str(batch_size)])

    # Learning rate
    lr = args.lr or config["default_lr"]
    cmd.extend(["--lr", str(lr)])

    # Image size (for YOLO)
    if model_type == "yolo":
        cmd.extend(["--imgsz", str(args.imgsz)])

    # Mixed precision
    if args.mixed_precision:
        cmd.append("--mixed-precision")

    # W&B
    if args.wandb:
        cmd.extend(["--wandb", "--wandb-project", args.wandb_project])

    # GPU selection
    if args.gpus and args.device != "cpu":
        cmd.extend(["--device", f"cuda:{args.gpus.split(',')[0]}"])

    return cmd


def run_training(cmd: List[str], logger, dry_run: bool = False) -> bool:
    """Run training command."""
    cmd_str = " ".join(cmd)
    logger.info(f"Running: {cmd_str}")

    if dry_run:
        logger.info("DRY RUN - skipping execution")
        return True

    try:
        # Run with real-time output
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        # Stream output
        for line in process.stdout:
            line = line.rstrip()
            if line:
                logger.info(f"  {line}")

        process.wait()

        if process.returncode == 0:
            logger.info(f"Training completed successfully")
            return True
        else:
            logger.error(f"Training failed with return code {process.returncode}")
            return False

    except Exception as e:
        logger.error(f"Training failed with exception: {e}")
        return False


def main():
    args = parse_args()

    # Setup logging
    setup_logging(level=args.log_level)
    logger = get_logger(__name__)

    # Parse models
    models = [m.strip() for m in args.models.split(",")]

    # Validate models
    invalid_models = [m for m in models if m not in MODEL_CONFIGS]
    if invalid_models:
        logger.error(f"Unknown models: {invalid_models}")
        logger.info(f"Available models: {list(MODEL_CONFIGS.keys())}")
        return 1

    # Get dataset path
    dataset_path = get_dataset_path(args.data_root, args.dataset)
    logger.info(f"Dataset path: {dataset_path}")

    if not dataset_path.exists():
        logger.error(f"Dataset not found: {dataset_path}")
        return 1

    # Check for annotations
    train_ann = dataset_path / "train" / "annotations.json"
    if not train_ann.exists():
        train_ann = dataset_path / "annotations" / "train.json"
    if not train_ann.exists():
        logger.warning(f"Training annotations not found in {dataset_path}")

    logger.info("=" * 60)
    logger.info("Training All Models")
    logger.info("=" * 60)
    logger.info(f"Dataset: {args.dataset} ({dataset_path})")
    logger.info(f"Models: {models}")
    logger.info(f"Epochs per model: {args.epochs}")
    logger.info(f"GPUs: {args.gpus}")

    # Track results
    results = {}
    total_start = time.time()

    for i, model in enumerate(models):
        model_start = time.time()
        logger.info(f"\n{'='*60}")
        logger.info(f"[{i+1}/{len(models)}] Training {model}")
        logger.info(f"{'='*60}")

        config = MODEL_CONFIGS[model]

        # Check if already trained
        if args.skip_trained and check_model_trained(args.log_dir, args.project, model):
            logger.info(f"Model {model} already trained (best.pth exists), skipping")
            results[model] = {"status": "skipped", "time": 0}
            continue

        # Build command
        cmd = build_train_command(model, config, dataset_path, args)

        # Run training
        success = run_training(cmd, logger, args.dry_run)

        model_time = time.time() - model_start
        results[model] = {
            "status": "success" if success else "failed",
            "time": model_time,
        }

        if not success:
            logger.error(f"Model {model} training failed!")
            if not args.continue_on_error:
                logger.error("Stopping due to error (use --continue-on-error to continue)")
                break
        else:
            logger.info(f"Model {model} completed in {model_time/60:.1f} minutes")

    total_time = time.time() - total_start

    # Summary
    logger.info(f"\n{'='*60}")
    logger.info("TRAINING SUMMARY")
    logger.info(f"{'='*60}")
    logger.info(f"Total time: {total_time/3600:.2f} hours")

    for model, result in results.items():
        status = result["status"]
        time_str = f"{result['time']/60:.1f} min" if result['time'] > 0 else "N/A"
        logger.info(f"  {model:20s} : {status:10s} ({time_str})")

    # Save summary
    import json
    summary_path = Path(args.log_dir) / args.project / "train_all_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, 'w') as f:
        json.dump({
            "dataset": args.dataset,
            "models": models,
            "epochs": args.epochs,
            "total_time_hours": total_time / 3600,
            "results": results,
        }, f, indent=2)

    logger.info(f"Summary saved to {summary_path}")

    # Exit code
    failed = [m for m, r in results.items() if r["status"] == "failed"]
    if failed:
        logger.error(f"Failed models: {failed}")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())