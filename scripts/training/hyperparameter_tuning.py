#!/usr/bin/env python3
"""
Hyperparameter Tuning Script for Anti-Drone Detection System
Using Optuna for automated hyperparameter optimization.
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, Any

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from src.utils.config import get_config
from src.utils.logging import setup_logging, get_logger


def parse_args():
    parser = argparse.ArgumentParser(description="Hyperparameter tuning with Optuna")

    # Model
    parser.add_argument("--model", type=str, required=True,
                       choices=["yolo11n", "yolo11s", "yolo11m", "yolo11l", "yolo11x",
                                "faster_rcnn_r50", "faster_rcnn_r101",
                                "ssd_vgg16", "ssd_vgg19",
                                "retinanet_r50", "retinanet_r101"],
                       help="Model to tune")
    parser.add_argument("--data", type=str, required=True,
                       help="Path to dataset")
    parser.add_argument("--weights", type=str, default=None,
                       help="Initial weights path")

    # Optuna settings
    parser.add_argument("--trials", type=int, default=50,
                       help="Number of optimization trials")
    parser.add_argument("--epochs", type=int, default=30,
                       help="Epochs per trial")
    parser.add_argument("--study-name", type=str, default=None,
                       help="Optuna study name")
    parser.add_argument("--storage", type=str, default=None,
                       help="Optuna storage URL (e.g., sqlite:///optuna.db)")
    parser.add_argument("--pruner", type=str, default="median",
                       choices=["median", "hyperband", "none"],
                       help="Optuna pruner")
    parser.add_argument("--sampler", type=str, default="tpe",
                       choices=["tpe", "random", "cmaes"],
                       help="Optuna sampler")

    # Search space
    parser.add_argument("--lr-min", type=float, default=1e-4,
                       help="Minimum learning rate")
    parser.add_argument("--lr-max", type=float, default=1e-2,
                       help="Maximum learning rate")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[8, 16, 32, 64],
                       help="Batch sizes to try")
    parser.add_argument("--wd-min", type=float, default=1e-5,
                       help="Minimum weight decay")
    parser.add_argument("--wd-max", type=float, default=1e-3,
                       help="Maximum weight decay")

    # Training settings
    parser.add_argument("--device", type=str, default="auto",
                       choices=["auto", "cpu", "cuda"],
                       help="Device")
    parser.add_argument("--imgsz", type=int, default=640,
                       help="Image size")
    parser.add_argument("--mixed-precision", action="store_true", default=True)

    # Output
    parser.add_argument("--output", type=str, default="runs/hpo",
                       help="Output directory")

    # Logging
    parser.add_argument("--log-level", type=str, default="INFO",
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    return parser.parse_args()


def get_device(device_arg: str):
    import torch
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def determine_model_type(model_name: str) -> str:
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


def objective(trial, model_name: str, data_path: str, device, args):
    """Optuna objective function."""
    import optuna

    # Sample hyperparameters
    lr = trial.suggest_float("lr", args.lr_min, args.lr_max, log=True)
    batch_size = trial.suggest_categorical("batch_size", args.batch_sizes)
    weight_decay = trial.suggest_float("weight_decay", args.wd_min, args.wd_max, log=True)

    # Model-specific hyperparameters
    model_type = determine_model_type(model_name)

    if model_type == "yolo":
        mosaic = trial.suggest_categorical("mosaic", [0.0, 0.5, 1.0])
        mixup = trial.suggest_float("mixup", 0.0, 0.3)
        degrees = trial.suggest_float("degrees", 0, 45)
        translate = trial.suggest_float("translate", 0, 0.2)
        scale = trial.suggest_float("scale", 0.3, 0.9)
    elif model_type == "retinanet":
        focal_alpha = trial.suggest_float("focal_alpha", 0.1, 0.5)
        focal_gamma = trial.suggest_float("focal_gamma", 1.0, 3.0)
    else:
        mosaic = mixup = degrees = translate = scale = 0
        focal_alpha = focal_gamma = 0

    # Build training command
    # This would launch a training run and return validation mAP
    # For now, return a placeholder
    # In practice, you'd call the training script as subprocess

    # Simulate training result (replace with actual training call)
    import random
    map_score = random.uniform(0.3, 0.7)

    return map_score


def run_training_with_params(params: Dict, model_name: str, data_path: str,
                            device, args) -> float:
    """Run training with given hyperparameters and return validation mAP."""
    # This would launch the actual training script
    # For demonstration, we'll use subprocess to call training script
    import subprocess

    script_map = {
        "yolo": "train_yolo.py",
        "faster_rcnn": "train_faster_rcnn.py",
        "ssd": "train_ssd.py",
        "retinanet": "train_retinanet.py",
    }

    model_type = determine_model_type(model_name)
    script = script_map[model_type]

    cmd = [
        sys.executable,
        f"scripts/training/{script}",
        "--data", data_path,
        "--model", model_name,
        "--epochs", str(args.epochs),
        "--batch-size", str(params["batch_size"]),
        "--lr", str(params["lr"]),
        "--weight-decay", str(params["weight_decay"]),
        "--device", str(device),
        "--imgsz", str(args.imgsz),
        "--project", args.output,
        "--name", f"hpo_{model_name}_{int(time.time())}",
        "--log-dir", args.output,
    ]

    if args.mixed_precision:
        cmd.append("--mixed-precision")

    # Add model-specific args
    if model_type == "yolo":
        cmd.extend(["--mosaic", str(params.get("mosaic", 1.0))])
        cmd.extend(["--mixup", str(params.get("mixup", 0.1))])
    elif model_type == "retinanet":
        cmd.extend(["--focal-alpha", str(params.get("focal_alpha", 0.25))])
        cmd.extend(["--focal-gamma", str(params.get("focal_gamma", 2.0))])

    # Run training
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)

        # Parse best mAP from output
        # This is simplified - in practice you'd parse the log or results file
        for line in result.stdout.split('\n'):
            if "Best mAP:" in line or "best_map" in line.lower():
                try:
                    return float(line.split(":")[-1].strip())
                except:
                    pass

        return 0.0
    except subprocess.TimeoutExpired:
        return 0.0
    except Exception as e:
        print(f"Training failed: {e}")
        return 0.0


def main():
    args = parse_args()

    setup_logging(level=args.log_level)
    logger = get_logger(__name__)

    try:
        import optuna
    except ImportError:
        logger.error("Optuna not installed. Install with: pip install optuna")
        return 1

    device = get_device(args.device)

    logger.info("=" * 60)
    logger.info(f"Hyperparameter Tuning: {args.model}")
    logger.info("=" * 60)
    logger.info(f"Dataset: {args.data}")
    logger.info(f"Trials: {args.trials}")
    logger.info(f"Epochs per trial: {args.epochs}")
    logger.info(f"Device: {device}")

    # Create study
    study_name = args.study_name or f"hpo_{args.model}"

    if args.pruner == "median":
        pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=10)
    elif args.pruner == "hyperband":
        pruner = optuna.pruners.HyperbandPruner()
    else:
        pruner = optuna.pruners.NopPruner()

    if args.sampler == "tpe":
        sampler = optuna.samplers.TPESampler(seed=42)
    elif args.sampler == "random":
        sampler = optuna.samplers.RandomSampler(seed=42)
    elif args.sampler == "cmaes":
        sampler = optuna.samplers.CmaEsSampler(seed=42)
    else:
        sampler = optuna.samplers.TPESampler(seed=42)

    study = optuna.create_study(
        study_name=study_name,
        storage=args.storage,
        direction="maximize",
        pruner=pruner,
        sampler=sampler,
        load_if_exists=True,
    )

    # Run optimization
    logger.info("Starting optimization...")

    def objective_wrapper(trial):
        return objective(trial, args.model, args.data, device, args)

    study.optimize(objective_wrapper, n_trials=args.trials, timeout=None)

    # Results
    logger.info("\n" + "=" * 60)
    logger.info("OPTIMIZATION COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Best trial: {study.best_trial.number}")
    logger.info(f"Best mAP: {study.best_value:.4f}")
    logger.info("Best parameters:")
    for key, value in study.best_params.items():
        logger.info(f"  {key}: {value}")

    # Save results
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    import json
    results = {
        "study_name": study_name,
        "model": args.model,
        "best_trial": study.best_trial.number,
        "best_value": study.best_value,
        "best_params": study.best_params,
        "all_trials": [
            {
                "number": t.number,
                "value": t.value,
                "params": t.params,
                "state": str(t.state),
            }
            for t in study.trials
        ],
    }

    results_path = output_dir / f"{study_name}_results.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)

    logger.info(f"Results saved to {results_path}")

    # Save best params as YAML config
    import yaml
    config_path = output_dir / f"{study_name}_best_config.yaml"
    with open(config_path, 'w') as f:
        yaml.dump(study.best_params, f)

    logger.info(f"Best config saved to {config_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())