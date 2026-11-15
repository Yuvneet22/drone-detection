#!/usr/bin/env python3
"""
Dataset Analysis Script for Anti-Drone Detection System
Analyze dataset statistics and generate reports.
"""

import argparse
import sys
import json
from pathlib import Path
from collections import Counter
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from src.utils.logging import setup_logging, get_logger


def parse_args():
    parser = argparse.ArgumentParser(description="Analyze dataset statistics")

    parser.add_argument("--data", type=str, required=True,
                       help="Path to dataset.yaml or dataset root")
    parser.add_argument("--format", type=str, default="auto",
                       choices=["auto", "yolo", "voc", "coco"],
                       help="Annotation format")
    parser.add_argument("--output", type=str, default=None,
                       help="Output directory for reports")
    parser.add_argument("--visualize", action="store_true", default=False,
                       help="Generate visualization plots")
    parser.add_argument("--split", type=str, default=None,
                       choices=["train", "val", "test", "all"],
                       help="Specific split to analyze")

    parser.add_argument("--log-level", type=str, default="INFO",
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    return parser.parse_args()


def parse_dataset_yaml(yaml_path: Path) -> dict:
    """Parse dataset.yaml file."""
    import yaml
    with open(yaml_path, 'r') as f:
        return yaml.safe_load(f)


def find_dataset_files(data_path: Path, format: str, split: str = None) -> dict:
    """Find dataset files based on format."""
    if format == "auto":
        # Try to detect from dataset.yaml
        yaml_path = data_path / "dataset.yaml"
        if yaml_path.exists():
            config = parse_dataset_yaml(yaml_path)
            base = data_path if config.get('path', '.') == '.' else Path(config['path'])
            splits = {}
            for s in ['train', 'val', 'test']:
                if split and s != split:
                    continue
                if s in config:
                    splits[s] = base / config[s]
            return splits

    # Default: look for standard structure
    splits = {}
    for s in ['train', 'val', 'test']:
        if split and s != split:
            continue
        split_dir = data_path / s
        if split_dir.exists():
            splits[s] = split_dir

    return splits


def analyze_yolo_dataset(split_dirs: dict, class_names: list = None) -> dict:
    """Analyze YOLO format dataset."""
    stats = {
        "splits": {},
        "total_images": 0,
        "total_objects": 0,
        "class_distribution": Counter(),
        "bbox_sizes": [],
        "aspect_ratios": [],
        "images_per_class": Counter(),
    }

    for split_name, split_dir in split_dirs.items():
        images_dir = split_dir / "images"
        labels_dir = split_dir / "labels"

        if not images_dir.exists() or not labels_dir.exists():
            # Try alternative structure
            images_dir = split_dir
            labels_dir = split_dir

        image_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
        image_files = [f for f in images_dir.rglob("*") if f.suffix.lower() in image_exts]

        split_stats = {
            "images": len(image_files),
            "objects": 0,
            "class_distribution": Counter(),
            "empty_images": 0,
        }

        for img_path in image_files:
            label_path = labels_dir / (img_path.stem + ".txt")

            if label_path.exists():
                with open(label_path, 'r') as f:
                    lines = f.readlines()

                if len(lines) == 0:
                    split_stats["empty_images"] += 1

                for line in lines:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        class_id = int(parts[0])
                        if class_names and class_id < len(class_names):
                            class_name = class_names[class_id]
                        else:
                            class_name = f"class_{class_id}"

                        split_stats["class_distribution"][class_name] += 1
                        stats["class_distribution"][class_name] += 1

                        # Bbox stats (normalized)
                        w, h = float(parts[3]), float(parts[4])
                        stats["bbox_sizes"].append(w * h)
                        stats["aspect_ratios"].append(w / h if h > 0 else 0)
                        split_stats["objects"] += 1
                        stats["total_objects"] += 1
            else:
                split_stats["empty_images"] += 1

        stats["splits"][split_name] = split_stats
        stats["total_images"] += split_stats["images"]

    return stats


def analyze_coco_dataset(ann_path: Path, class_names: list = None) -> dict:
    """Analyze COCO format dataset."""
    with open(ann_path, 'r') as f:
        coco = json.load(f)

    # Build category map
    cat_map = {cat['id']: cat['name'] for cat in coco['categories']}

    # Group annotations by image
    ann_by_img = {}
    for ann in coco['annotations']:
        img_id = ann['image_id']
        if img_id not in ann_by_img:
            ann_by_img[img_id] = []
        ann_by_img[img_id].append(ann)

    stats = {
        "total_images": len(coco['images']),
        "total_objects": len(coco['annotations']),
        "class_distribution": Counter(),
        "bbox_sizes": [],
        "aspect_ratios": [],
        "images_per_class": Counter(),
        "split_distribution": Counter(),
    }

    for img in coco['images']:
        img_anns = ann_by_img.get(img['id'], [])
        classes_in_img = set()

        for ann in img_anns:
            cat_name = cat_map.get(ann['category_id'], 'unknown')
            if class_names and cat_name not in class_names:
                continue

            stats["class_distribution"][cat_name] += 1
            classes_in_img.add(cat_name)

            x, y, w, h = ann['bbox']
            stats["bbox_sizes"].append(w * h)
            stats["aspect_ratios"].append(w / h if h > 0 else 0)

        for cat in classes_in_img:
            stats["images_per_class"][cat] += 1

    return stats


def print_statistics(stats: dict, class_names: list = None):
    """Print dataset statistics."""
    print("\n" + "=" * 60)
    print("DATASET STATISTICS")
    print("=" * 60)

    print(f"\nTotal Images: {stats['total_images']}")
    print(f"Total Objects: {stats['total_objects']}")
    print(f"Avg Objects/Image: {stats['total_objects']/max(1, stats['total_images']):.2f}")

    # Per-split stats
    if "splits" in stats:
        print("\nPer-Split Statistics:")
        for split_name, split_stats in stats["splits"].items():
            print(f"  {split_name}:")
            print(f"    Images: {split_stats['images']}")
            print(f"    Objects: {split_stats['objects']}")
            print(f"    Empty Images: {split_stats['empty_images']} ({split_stats['empty_images']/max(1, split_stats['images'])*100:.1f}%)")

    # Class distribution
    print("\nClass Distribution:")
    for class_name, count in stats["class_distribution"].most_common():
        pct = count / max(1, stats['total_objects']) * 100
        print(f"  {class_name}: {count} ({pct:.1f}%)")

    # Bbox statistics
    if stats["bbox_sizes"]:
        bbox_sizes = np.array(stats["bbox_sizes"])
        aspect_ratios = np.array(stats["aspect_ratios"])

        print("\nBounding Box Statistics (normalized):")
        print(f"  Area - Mean: {np.mean(bbox_sizes):.6f}, Median: {np.median(bbox_sizes):.6f}")
        print(f"  Area - Min: {np.min(bbox_sizes):.6f}, Max: {np.max(bbox_sizes):.6f}")
        print(f"  Aspect Ratio - Mean: {np.mean(aspect_ratios):.3f}, Median: {np.median(aspect_ratios):.3f}")

        # Size categories
        small = np.sum(bbox_sizes < 32*32 / (640*640))  # Assuming 640x640
        medium = np.sum((bbox_sizes >= 32*32 / (640*640)) & (bbox_sizes < 96*96 / (640*640)))
        large = np.sum(bbox_sizes >= 96*96 / (640*640))
        print(f"  Size Distribution: Small: {small}, Medium: {medium}, Large: {large}")


def generate_visualizations(stats: dict, output_dir: Path):
    """Generate visualization plots."""
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        print("Matplotlib/Seaborn not available for visualizations")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_style("whitegrid")

    # Class distribution
    if stats["class_distribution"]:
        plt.figure(figsize=(10, 6))
        classes = list(stats["class_distribution"].keys())
        counts = list(stats["class_distribution"].values())
        plt.bar(classes, counts)
        plt.title("Class Distribution")
        plt.xlabel("Class")
        plt.ylabel("Count")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(output_dir / "class_distribution.png", dpi=150)
        plt.close()

    # Bbox size distribution
    if stats["bbox_sizes"]:
        plt.figure(figsize=(12, 4))

        plt.subplot(1, 2, 1)
        plt.hist(stats["bbox_sizes"], bins=50, edgecolor='black', alpha=0.7)
        plt.yscale('log')
        plt.title("Bounding Box Area Distribution (log scale)")
        plt.xlabel("Area (normalized)")
        plt.ylabel("Frequency (log)")

        plt.subplot(1, 2, 2)
        plt.hist(stats["aspect_ratios"], bins=50, edgecolor='black', alpha=0.7)
        plt.title("Aspect Ratio Distribution")
        plt.xlabel("Aspect Ratio (w/h)")
        plt.ylabel("Frequency")

        plt.tight_layout()
        plt.savefig(output_dir / "bbox_statistics.png", dpi=150)
        plt.close()

    # Split comparison
    if "splits" in stats and len(stats["splits"]) > 1:
        plt.figure(figsize=(10, 6))
        splits = list(stats["splits"].keys())
        images = [stats["splits"][s]["images"] for s in splits]
        objects = [stats["splits"][s]["objects"] for s in splits]

        x = np.arange(len(splits))
        width = 0.35
        plt.bar(x - width/2, images, width, label='Images', alpha=0.8)
        plt.bar(x + width/2, objects, width, label='Objects', alpha=0.8)
        plt.xlabel('Split')
        plt.ylabel('Count')
        plt.title('Images and Objects per Split')
        plt.xticks(x, splits)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / "split_comparison.png", dpi=150)
        plt.close()

    print(f"Visualizations saved to {output_dir}")


def main():
    args = parse_args()

    setup_logging(level=args.log_level)
    logger = get_logger(__name__)

    data_path = Path(args.data)

    if not data_path.exists():
        logger.error(f"Data path not found: {data_path}")
        return 1

    # Load class names
    class_names = None
    classes_file = data_path / "classes.txt"
    if classes_file.exists():
        with open(classes_file, 'r') as f:
            class_names = [line.strip() for line in f if line.strip()]

    # Also check dataset.yaml
    yaml_path = data_path / "dataset.yaml"
    if yaml_path.exists():
        import yaml
        with open(yaml_path, 'r') as f:
            config = yaml.safe_load(f)
        if 'names' in config:
            if isinstance(config['names'], dict):
                class_names = [config['names'][i] for i in sorted(config['names'].keys())]
            elif isinstance(config['names'], list):
                class_names = config['names']

    logger.info(f"Analyzing dataset: {data_path}")
    logger.info(f"Format: {args.format}")
    logger.info(f"Classes: {class_names}")

    # Analyze based on format
    if args.format == "coco" or (args.format == "auto" and (data_path / "annotations.json").exists()):
        ann_file = data_path / "annotations.json"
        if not ann_file.exists():
            # Try to find in subdirs
            ann_files = list(data_path.rglob("*.json"))
            if ann_files:
                ann_file = ann_files[0]

        if ann_file.exists():
            stats = analyze_coco_dataset(ann_file, class_names)
        else:
            logger.error("No COCO annotation file found")
            return 1
    else:
        # YOLO/VOC format
        splits = find_dataset_files(data_path, args.format, args.split)
        if not splits:
            logger.error("No dataset splits found")
            return 1

        stats = analyze_yolo_dataset(splits, class_names)

    # Print statistics
    print_statistics(stats, class_names)

    # Save stats
    if args.output:
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Convert Counter to dict for JSON serialization
        stats_serializable = {}
        for k, v in stats.items():
            if isinstance(v, Counter):
                stats_serializable[k] = dict(v)
            elif isinstance(v, dict):
                stats_serializable[k] = {}
                for sk, sv in v.items():
                    if isinstance(sv, Counter):
                        stats_serializable[k][sk] = dict(sv)
                    else:
                        stats_serializable[k][sk] = sv
            else:
                stats_serializable[k] = v

        stats_path = output_dir / "dataset_stats.json"
        with open(stats_path, 'w') as f:
            json.dump(stats_serializable, f, indent=2)

        logger.info(f"Statistics saved to {stats_path}")

        if args.visualize:
            generate_visualizations(stats, output_dir)

    return 0


if __name__ == "__main__":
    sys.exit(main())