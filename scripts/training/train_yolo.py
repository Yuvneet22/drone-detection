#!/usr/bin/env python3
"""
YOLO Training Script
Trains YOLO model for drone detection.
"""
import argparse
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.detection.yolo_detector import YOLODetector
from src.detection.base import ModelFactory
from src.utils.config import get_config
from src.utils.logging import setup_logging, get_logger


logger = get_logger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Train YOLO model for drone detection")
    parser.add_argument("--data", type=str, required=True, help="Path to dataset YAML file")
    parser.add_argument("--model", type=str, default="yolo11n", help="Model variant (yolo11n, yolo11s, yolo11m, yolo11l, yolo11x)")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--device", type=str, default="auto", help="Device (auto, cuda, cpu, mps)")
    parser.add_argument("--weights", type=str, default=None, help="Initial weights path")
    parser.add_argument("--resume", action="store_true", help="Resume from last checkpoint")
    parser.add_argument("--project", type=str, default="drone_detection", help="Project name")
    parser.add_argument("--name", type=str, default="yolo_train", help="Experiment name")
    parser.add_argument("--config", type=str, default=None, help="Custom config file")

    args = parser.parse_args()

    # Setup logging
    setup_logging()

    # Load config
    config = get_config()
    if args.config:
        # Merge custom config
        pass

    # Get model config
    model_config = config.get_model_config(args.model)

    # Create detector
    detector = ModelFactory.create(
        model_type="yolo",
        model_id=args.model,
        config=model_config,
        device=args.device,
    )

    # Load weights if provided
    if args.weights:
        detector.load_model(args.weights)
    else:
        detector.load_model()  # Load default pretrained

    # Train
    logger.info(f"Starting YOLO training: {args.model}")
    logger.info(f"Dataset: {args.data}")
    logger.info(f"Epochs: {args.epochs}, Batch: {args.batch_size}, ImgSize: {args.imgsz}")

    try:
        results = detector.train(
            data_yaml=args.data,
            epochs=args.epochs,
            batch_size=args.batch_size,
            imgsz=args.imgsz,
            project=args.project,
            name=args.name,
            resume=args.resume,
        )

        logger.info("Training completed successfully!")
        logger.info(f"Best mAP@0.5: {results.get('best_mAP50', 0):.4f}")
        logger.info(f"Best mAP@0.5:0.95: {results.get('best_mAP50_95', 0):.4f}")
        logger.info(f"Best epoch: {results.get('best_epoch', -1)}")
        logger.info(f"Weights saved to: {results.get('weights_path', 'N/A')}")

    except Exception as e:
        logger.error(f"Training failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()