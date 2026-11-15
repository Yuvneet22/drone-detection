#!/usr/bin/env python3
"""
Batch Inference Script for Anti-Drone Detection System
Process multiple images/videos in batch mode.
"""

import argparse
import sys
import time
import cv2
import numpy as np
from pathlib import Path
from typing import List, Optional
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from src.detection.base import ModelFactory, DetectionResult
from src.utils.config import get_config
from src.utils.logging import setup_logging, get_logger


def parse_args():
    parser = argparse.ArgumentParser(description="Batch inference for drone detection")

    # Input/Output
    parser.add_argument("--input", type=str, required=True,
                       help="Input directory or file path")
    parser.add_argument("--output", type=str, default="results/batch",
                       help="Output directory")
    parser.add_argument("--recursive", action="store_true", default=True,
                       help="Recursively search subdirectories")

    # Model
    parser.add_argument("--model", type=str, default="yolo11n",
                       choices=["yolo11n", "yolo11s", "yolo11m", "yolo11l", "yolo11x",
                                "faster_rcnn_r50", "faster_rcnn_r101",
                                "ssd_vgg16", "ssd_vgg19",
                                "retinanet_r50", "retinanet_r101"],
                       help="Model to use")
    parser.add_argument("--weights", type=str, default=None,
                       help="Path to custom weights")
    parser.add_argument("--conf", type=float, default=0.25,
                       help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45,
                       help="IoU threshold")
    parser.add_argument("--device", type=str, default="auto",
                       choices=["auto", "cpu", "cuda", "mps"],
                       help="Inference device")
    parser.add_argument("--input-size", type=int, default=640,
                       help="Model input size")

    # Processing
    parser.add_argument("--batch-size", type=int, default=8,
                       help="Batch size for inference")
    parser.add_argument("--workers", type=int, default=4,
                       help="Number of worker threads for I/O")
    parser.add_argument("--sample-rate", type=int, default=1,
                       help="Process every Nth frame (for videos)")

    # Output options
    parser.add_argument("--save-annotated", action="store_true", default=True,
                       help="Save annotated images")
    parser.add_argument("--save-crops", action="store_true", default=False,
                       help="Save cropped detections")
    parser.add_argument("--save-txt", action="store_true", default=False,
                       help="Save YOLO format labels")
    parser.add_argument("--save-json", action="store_true", default=True,
                       help="Save JSON results")
    parser.add_argument("--save-video", action="store_true", default=False,
                       help="Save annotated video (for video input)")

    # Visualization
    parser.add_argument("--line-thickness", type=int, default=2,
                       help="Bounding box line thickness")
    parser.add_argument("--font-scale", type=float, default=0.6,
                       help="Font scale for labels")
    parser.add_argument("--hide-labels", action="store_true", default=False,
                       help="Hide class labels")
    parser.add_argument("--hide-conf", action="store_true", default=False,
                       help="Hide confidence scores")

    # Logging
    parser.add_argument("--log-level", type=str, default="INFO",
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--log-file", type=str, default=None)

    return parser.parse_args()


def get_image_files(input_path: Path, recursive: bool) -> List[Path]:
    """Get list of image files."""
    extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}
    if recursive:
        files = [f for f in input_path.rglob('*') if f.suffix.lower() in extensions]
    else:
        files = [f for f in input_path.glob('*') if f.suffix.lower() in extensions]
    return sorted(files)


def get_video_files(input_path: Path, recursive: bool) -> List[Path]:
    """Get list of video files."""
    extensions = {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.webm'}
    if recursive:
        files = [f for f in input_path.rglob('*') if f.suffix.lower() in extensions]
    else:
        files = [f for f in input_path.glob('*') if f.suffix.lower() in extensions]
    return sorted(files)


def draw_detections(
    image: np.ndarray,
    detections,
    colors: dict,
    line_thickness: int = 2,
    font_scale: float = 0.6,
    show_labels: bool = True,
    show_conf: bool = True,
) -> np.ndarray:
    """Draw detections on image."""
    annotated = image.copy()

    for det in detections:
        color = colors.get(det.class_name, colors.get('default', (255, 0, 0)))

        # Draw box
        cv2.rectangle(
            annotated,
            (det.x_min, det.y_min),
            (det.x_max, det.y_max),
            color,
            line_thickness
        )

        if show_labels:
            if show_conf:
                label = f"{det.class_name}: {det.confidence:.2f}"
            else:
                label = det.class_name

            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
            cv2.rectangle(
                annotated,
                (det.x_min, det.y_min - h - 8),
                (det.x_min + w, det.y_min),
                color,
                -1
            )
            cv2.putText(
                annotated,
                label,
                (det.x_min, det.y_min - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                2
            )

    return annotated


def save_yolo_labels(detections, image_shape, output_path: Path):
    """Save detections in YOLO format."""
    h, w = image_shape[:2]
    with open(output_path, 'w') as f:
        for det in detections:
            x_center = (det.x_min + det.x_max) / 2 / w
            y_center = (det.y_min + det.y_max) / 2 / h
            width = (det.x_max - det.x_min) / w
            height = (det.y_max - det.y_min) / h
            f.write(f"{det.class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")


def save_crops(image: np.ndarray, detections, output_dir: Path, prefix: str):
    """Save cropped detections."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for i, det in enumerate(detections):
        crop = image[det.y_min:det.y_max, det.x_min:det.x_max]
        if crop.size > 0:
            filename = f"{prefix}_{det.class_name}_{i}_conf{det.confidence:.2f}.jpg"
            cv2.imwrite(str(output_dir / filename), crop)


def process_image(
    detector,
    image_path: Path,
    output_dir: Path,
    args,
    colors: dict,
) -> dict:
    """Process a single image."""
    # Load image
    image = cv2.imread(str(image_path))
    if image is None:
        return {"error": f"Failed to load {image_path}", "path": str(image_path)}

    # Run detection
    start_time = time.perf_counter()
    result = detector.predict(image, conf_thres=args.conf, iou_thres=args.iou)
    inference_time = (time.perf_counter() - start_time) * 1000

    # Prepare output paths
    rel_path = image_path.relative_to(args.input) if image_path.is_absolute() else image_path
    stem = rel_path.stem
    out_subdir = output_dir / rel_path.parent
    out_subdir.mkdir(parents=True, exist_ok=True)

    result_data = {
        "image": str(image_path),
        "shape": image.shape[:2],
        "inference_time_ms": inference_time,
        "detections": [
            {
                "class_id": det.class_id,
                "class_name": det.class_name,
                "confidence": det.confidence,
                "bbox": [det.x_min, det.y_min, det.x_max, det.y_max],
                "bbox_normalized": [
                    det.x_min / image.shape[1],
                    det.y_min / image.shape[0],
                    det.x_max / image.shape[1],
                    det.y_max / image.shape[0],
                ]
            }
            for det in result.detections
        ]
    }

    # Save annotated image
    if args.save_annotated:
        annotated = draw_detections(
            image, result.detections, colors,
            line_thickness=args.line_thickness,
            font_scale=args.font_scale,
            show_labels=not args.hide_labels,
            show_conf=not args.hide_conf,
        )
        cv2.imwrite(str(out_subdir / f"annotated_{rel_path.name}"), annotated)

    # Save JSON
    if args.save_json:
        json_path = out_subdir / f"{stem}.json"
        with open(json_path, 'w') as f:
            json.dump(result_data, f, indent=2)

    # Save YOLO labels
    if args.save_txt:
        txt_path = out_subdir / f"{stem}.txt"
        save_yolo_labels(result.detections, image.shape, txt_path)

    # Save crops
    if args.save_crops:
        crops_dir = out_subdir / "crops"
        save_crops(image, result.detections, crops_dir, stem)

    return result_data


def process_video(
    detector,
    video_path: Path,
    output_dir: Path,
    args,
    colors: dict,
) -> dict:
    """Process a video file."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"error": f"Failed to open {video_path}", "path": str(video_path)}

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Output video writer
    video_writer = None
    if args.save_video:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out_video_path = output_dir / f"annotated_{video_path.name}"
        video_writer = cv2.VideoWriter(str(out_video_path), fourcc, fps, (width, height))

    frame_results = []
    frame_count = 0
    processed_count = 0

    pbar = tqdm(total=total_frames, desc=f"Processing {video_path.name}", unit="frame")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        pbar.update(1)

        # Sample frames
        if frame_count % args.sample_rate != 0:
            if video_writer:
                video_writer.write(frame)
            continue

        # Run detection
        start_time = time.perf_counter()
        result = detector.predict(frame, conf_thres=args.conf, iou_thres=args.iou)
        inference_time = (time.perf_counter() - start_time) * 1000

        frame_data = {
            "frame": frame_count,
            "timestamp": frame_count / fps,
            "inference_time_ms": inference_time,
            "detections": [
                {
                    "class_id": det.class_id,
                    "class_name": det.class_name,
                    "confidence": det.confidence,
                    "bbox": [det.x_min, det.y_min, det.x_max, det.y_max],
                }
                for det in result.detections
            ]
        }
        frame_results.append(frame_data)
        processed_count += 1

        # Write annotated frame
        if video_writer:
            annotated = draw_detections(
                frame, result.detections, colors,
                line_thickness=args.line_thickness,
                font_scale=args.font_scale,
                show_labels=not args.hide_labels,
                show_conf=not args.hide_conf,
            )
            video_writer.write(annotated)

    pbar.close()
    cap.release()
    if video_writer:
        video_writer.release()

    # Save video results JSON
    if args.save_json:
        json_path = output_dir / f"{video_path.stem}_results.json"
        with open(json_path, 'w') as f:
            json.dump({
                "video": str(video_path),
                "fps": fps,
                "width": width,
                "height": height,
                "total_frames": total_frames,
                "processed_frames": processed_count,
                "sample_rate": args.sample_rate,
                "frames": frame_results
            }, f, indent=2)

    return {
        "video": str(video_path),
        "processed_frames": processed_count,
        "total_frames": total_frames,
    }


def main():
    args = parse_args()

    # Setup logging
    setup_logging(log_file=args.log_file, level=args.log_level)
    logger = get_logger(__name__)

    # Resolve input path
    input_path = Path(args.input).resolve()
    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Determine model type
    model_name = args.model.lower()
    if model_name.startswith("yolo"):
        model_type = "yolo"
    elif model_name.startswith("faster_rcnn"):
        model_type = "faster_rcnn"
    elif model_name.startswith("ssd"):
        model_type = "ssd"
    elif model_name.startswith("retinanet"):
        model_type = "retinanet"
    else:
        model_type = "yolo"

    logger.info("=" * 60)
    logger.info("Batch Inference Starting")
    logger.info("=" * 60)
    logger.info(f"Model: {model_type}/{model_name}")
    logger.info(f"Input: {input_path}")
    logger.info(f"Output: {output_dir}")
    logger.info(f"Thresholds: conf={args.conf}, iou={args.iou}")

    # Initialize detector
    config = get_config()
    model_config = config.get_model_config(model_name)
    model_config['conf_thres'] = args.conf
    model_config['iou_thres'] = args.iou
    model_config['device'] = args.device
    model_config['imgsz'] = args.input_size

    detector = ModelFactory.create(model_type, model_name, model_config)
    if args.weights:
        detector.load_model(args.weights)
    else:
        detector.load_model()

    logger.info("Model loaded successfully")

    # Colors for visualization
    colors = {
        'drone': (0, 255, 0),
        'default': (255, 0, 0),
    }

    # Get files
    image_files = get_image_files(input_path, args.recursive)
    video_files = get_video_files(input_path, args.recursive)

    logger.info(f"Found {len(image_files)} images, {len(video_files)} videos")

    all_results = []
    start_time = time.time()

    # Process images
    if image_files:
        logger.info(f"Processing {len(image_files)} images...")
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(process_image, detector, img, output_dir, args, colors): img
                for img in image_files
            }

            for future in tqdm(as_completed(futures), total=len(futures), desc="Images"):
                result = future.result()
                all_results.append(result)

    # Process videos
    if video_files:
        logger.info(f"Processing {len(video_files)} videos...")
        for video_path in tqdm(video_files, desc="Videos"):
            result = process_video(detector, video_path, output_dir, args, colors)
            all_results.append(result)

    total_time = time.time() - start_time

    # Save summary
    summary = {
        "model": f"{model_type}/{model_name}",
        "weights": args.weights,
        "input": str(input_path),
        "output": str(output_dir),
        "thresholds": {"conf": args.conf, "iou": args.iou},
        "total_time_seconds": total_time,
        "images_processed": len(image_files),
        "videos_processed": len(video_files),
        "results": all_results
    }

    summary_path = output_dir / "batch_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Batch inference completed in {total_time:.1f}s")
    logger.info(f"Results saved to {output_dir}")
    logger.info(f"Summary saved to {summary_path}")


if __name__ == "__main__":
    main()