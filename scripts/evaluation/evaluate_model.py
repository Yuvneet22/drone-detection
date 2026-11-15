#!/usr/bin/env python3
"""
Model Evaluation Script for Anti-Drone Detection System
Evaluate trained models on validation/test sets with detailed metrics.
"""

import argparse
import sys
import time
import json
from pathlib import Path
from typing import Dict, List, Optional

import torch
import numpy as np
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from src.detection.base import ModelFactory, DetectionResult
from src.utils.config import get_config
from src.utils.logging import setup_logging, get_logger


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


class DroneDataset(torch.utils.data.Dataset):
    """COCO format dataset for drone detection."""

    def __init__(self, root, ann_file, transforms=None):
        from pycocotools.coco import COCO
        self.root = Path(root)
        self.coco = COCO(ann_file)
        self.ids = list(sorted(self.coco.imgs.keys()))
        self.transforms = transforms

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        coco = self.coco
        img_id = self.ids[idx]
        ann_ids = coco.getAnnIds(imgIds=img_id)
        anns = coco.loadAnns(ann_ids)

        # Load image
        img_info = coco.loadImgs(img_id)[0]
        img_path = self.root / img_info["file_name"]

        import cv2
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Prepare targets
        boxes = []
        labels = []
        areas = []
        iscrowd = []

        for ann in anns:
            x, y, w, h = ann["bbox"]
            boxes.append([x, y, x + w, y + h])
            labels.append(ann["category_id"])
            areas.append(ann["area"])
            iscrowd.append(ann.get("iscrowd", 0))

        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)
        areas = torch.as_tensor(areas, dtype=torch.float32)
        iscrowd = torch.as_tensor(iscrowd, dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([img_id]),
            "area": areas,
            "iscrowd": iscrowd,
        }

        if self.transforms:
            img, target = self.transforms(img, target)

        return img, target, img_path


def get_val_transforms(input_size: int = 640):
    """Get validation transforms."""
    import torchvision.transforms.v2 as T

    transforms = []
    transforms.append(T.ToImage())
    transforms.append(T.ToDtype(torch.float32, scale=True))
    transforms.append(T.Resize((input_size, input_size)))
    transforms.append(T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]))

    return T.Compose(transforms)


def collate_fn(batch):
    """Collate function for DataLoader."""
    return tuple(zip(*batch))


def run_coco_evaluation(model, data_loader, device, conf_thres: float, iou_thres: float) -> Dict:
    """Run COCO evaluation."""
    from pycocotools.cocoeval import COCOeval
    from pycocotools.coco import COCO

    model.eval()

    coco_gt = data_loader.dataset.coco
    results = []

    with torch.no_grad():
        for images, targets, _ in tqdm(data_loader, desc="Evaluating"):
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

        metrics = {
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

        # Per-class metrics
        coco_eval.params.catIds = [1]  # drone class
        coco_eval.evaluate()
        coco_eval.accumulate()
        # coco_eval.summarize()  # Would print again

        return metrics
    else:
        return {k: 0.0 for k in ["mAP", "mAP50", "mAP75", "mAP_small", "mAP_medium", "mAP_large",
                                 "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large"]}


def run_benchmark(model, device, input_size: int, runs: int = 100) -> Dict:
    """Run inference benchmark."""
    import cv2

    model.eval()

    # Create dummy input
    dummy = torch.randn(1, 3, input_size, input_size, device=device)

    # Warmup
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy)

    # Synchronize
    if device.type == "cuda":
        torch.cuda.synchronize()

    # Benchmark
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
        "mean_ms": float(np.mean(times)),
        "median_ms": float(np.median(times)),
        "std_ms": float(np.std(times)),
        "min_ms": float(np.min(times)),
        "max_ms": float(np.max(times)),
        "p50_ms": float(np.percentile(times, 50)),
        "p90_ms": float(np.percentile(times, 90)),
        "p95_ms": float(np.percentile(times, 95)),
        "p99_ms": float(np.percentile(times, 99)),
        "fps": float(1000 / np.mean(times)),
        "runs": runs,
    }


def visualize_predictions(model, data_loader, device, output_dir: Path, num_vis: int,
                         conf_thres: float, class_names: List[str]):
    """Save visualization images."""
    import cv2

    output_dir.mkdir(parents=True, exist_ok=True)
    model.eval()

    colors = {
        'drone': (0, 255, 0),
        0: (0, 255, 0),
        'default': (255, 0, 0),
    }

    saved = 0
    with torch.no_grad():
        for images, targets, img_paths in tqdm(data_loader, desc="Visualizing"):
            if saved >= num_vis:
                break

            images = [img.to(device) for img in images]
            outputs = model(images)

            for img_tensor, target, output, img_path in zip(images, targets, outputs, img_paths):
                if saved >= num_vis:
                    break

                # Convert tensor to image
                img = img_tensor.cpu().numpy().transpose(1, 2, 0)
                img = (img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])) * 255
                img = np.clip(img, 0, 255).astype(np.uint8)
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

                h, w = img.shape[:2]

                # Draw ground truth (green)
                gt_boxes = target["boxes"].cpu().numpy()
                for box in gt_boxes:
                    x1, y1, x2, y2 = box.astype(int)
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(img, "GT", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

                # Draw predictions (blue)
                boxes = output["boxes"].cpu().numpy()
                scores = output["scores"].cpu().numpy()
                labels = output["labels"].cpu().numpy()

                for box, score, label in zip(boxes, scores, labels):
                    if score < conf_thres:
                        continue
                    x1, y1, x2, y2 = box.astype(int)
                    class_name = class_names[label] if label < len(class_names) else f"class_{label}"
                    cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 2)
                    cv2.putText(img, f"{class_name}: {score:.2f}", (x1, y1 - 5),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

                # Save
                out_path = output_dir / f"vis_{saved:04d}_{img_path.name}"
                cv2.imwrite(str(out_path), img)
                saved += 1


def main():
    args = parse_args()

    # Setup logging
    setup_logging(log_file=args.log_file, level=args.log_level)
    logger = get_logger(__name__)

    # Device
    device = get_device(args.device)
    logger.info(f"Using device: {device}")

    # Model type
    model_type = determine_model_type(args.model)

    # Output directory
    output_dir = Path(args.output) / args.model / args.split
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info(f"Model Evaluation: {model_type}/{args.model}")
    logger.info("=" * 60)
    logger.info(f"Weights: {args.weights}")
    logger.info(f"Data: {args.data} (split: {args.split})")
    logger.info(f"Thresholds: conf={args.conf}, iou={args.iou}")
    logger.info(f"Output: {output_dir}")

    # Load model
    config = get_config()
    model_config = config.get_model_config(args.model)
    model_config['conf_thres'] = args.conf
    model_config['iou_thres'] = args.iou
    model_config['device'] = str(device)
    model_config['imgsz'] = args.input_size

    detector = ModelFactory.create(model_type, args.model, model_config)
    detector.load_model(args.weights)

    # Get underlying model for evaluation
    if hasattr(detector, 'model'):
        model = detector.model
    else:
        model = detector

    model.eval()
    model.to(device)

    # Data
    logger.info("Loading dataset...")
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

    val_transforms = get_val_transforms(args.input_size)

    val_dataset = DroneDataset(data_root / args.split, ann_file, val_transforms)
    logger.info(f"Validation samples: {len(val_dataset)}")

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    # Class names
    class_names = ["background", "drone"]

    # COCO Evaluation
    logger.info("Running COCO evaluation...")
    eval_start = time.time()
    metrics = run_coco_evaluation(model, val_loader, device, args.conf, args.iou)
    eval_time = time.time() - eval_start

    logger.info(f"Evaluation completed in {eval_time:.1f}s")
    logger.info(f"mAP@0.5:0.95: {metrics['mAP']:.4f}")
    logger.info(f"mAP@0.5:      {metrics['mAP50']:.4f}")
    logger.info(f"mAP@0.75:     {metrics['mAP75']:.4f}")
    logger.info(f"mAP_small:    {metrics['mAP_small']:.4f}")
    logger.info(f"mAP_medium:   {metrics['mAP_medium']:.4f}")
    logger.info(f"mAP_large:    {metrics['mAP_large']:.4f}")
    logger.info(f"AR@1:         {metrics['AR1']:.4f}")
    logger.info(f"AR@10:        {metrics['AR10']:.4f}")
    logger.info(f"AR@100:       {metrics['AR100']:.4f}")

    # Benchmark
    benchmark_results = {}
    if args.benchmark:
        logger.info("Running inference benchmark...")
        benchmark_results = run_benchmark(model, device, args.input_size, args.benchmark_runs)
        logger.info(f"Mean inference time: {benchmark_results['mean_ms']:.1f} ms")
        logger.info(f"FPS: {benchmark_results['fps']:.1f}")
        logger.info(f"P95: {benchmark_results['p95_ms']:.1f} ms")

    # Visualizations
    if args.save_visualizations:
        logger.info("Saving visualizations...")
        vis_dir = output_dir / "visualizations"
        visualize_predictions(model, val_loader, device, vis_dir, args.num_vis, args.conf, class_names)
        logger.info(f"Visualizations saved to {vis_dir}")

    # Save results
    results = {
        "model": f"{model_type}/{args.model}",
        "weights": args.weights,
        "dataset": str(data_root),
        "split": args.split,
        "thresholds": {"conf": args.conf, "iou": args.iou},
        "input_size": args.input_size,
        "device": str(device),
        "evaluation_time_seconds": eval_time,
        "metrics": metrics,
        "benchmark": benchmark_results,
    }

    results_path = output_dir / "evaluation_results.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)

    logger.info(f"Results saved to {results_path}")

    # Print summary table
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"Model: {model_type}/{args.model}")
    print(f"Split: {args.split}")
    print(f"mAP@0.5:0.95: {metrics['mAP']:.4f}")
    print(f"mAP@0.5:      {metrics['mAP50']:.4f}")
    print(f"mAP@0.75:     {metrics['mAP75']:.4f}")
    if benchmark_results:
        print(f"Inference time: {benchmark_results['mean_ms']:.1f} ms ({benchmark_results['fps']:.1f} FPS)")
    print("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())