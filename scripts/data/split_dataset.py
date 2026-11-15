#!/usr/bin/env python3
"""
Dataset Splitter for Anti-Drone Detection System
Split dataset into train/val/test sets with stratification.
"""

import argparse
import sys
import random
import shutil
from pathlib import Path
from typing import List, Dict, Tuple
from collections import defaultdict

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from src.utils.logging import setup_logging, get_logger


def parse_args():
    parser = argparse.ArgumentParser(description="Split dataset into train/val/test")

    parser.add_argument("--input", type=str, required=True,
                       help="Input directory with images and labels")
    parser.add_argument("--output", type=str, required=True,
                       help="Output directory for split dataset")
    parser.add_argument("--train-split", type=float, default=0.7,
                       help="Training set ratio")
    parser.add_argument("--val-split", type=float, default=0.2,
                       help="Validation set ratio")
    parser.add_argument("--test-split", type=float, default=0.1,
                       help="Test set ratio")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed for reproducibility")
    parser.add_argument("--stratify", action="store_true", default=True,
                       help="Stratify by class distribution")
    parser.add_argument("--format", type=str, default="yolo",
                       choices=["yolo", "voc", "coco"],
                       help="Annotation format")
    parser.add_argument("--classes", type=str, nargs="+", default=None,
                       help="Class names")
    parser.add_argument("--copy", action="store_true", default=True,
                       help="Copy files instead of moving")
    parser.add_argument("--dry-run", action="store_true", default=False,
                       help="Show what would be done without copying")

    parser.add_argument("--log-level", type=str, default="INFO",
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    return parser.parse_args()


def find_image_label_pairs(input_dir: Path, format: str, recursive: bool = True) -> List[Tuple[Path, Path]]:
    """Find matching image and label files."""
    pairs = []

    if format == "yolo":
        # Look for images with corresponding .txt labels
        image_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
        label_dir = input_dir / "labels"

        if label_dir.exists():
            for img_path in input_dir.rglob("*"):
                if img_path.suffix.lower() in image_exts:
                    label_path = label_dir / (img_path.stem + ".txt")
                    if label_path.exists():
                        pairs.append((img_path, label_path))
        else:
            # Labels in same directory
            for img_path in input_dir.rglob("*"):
                if img_path.suffix.lower() in image_exts:
                    label_path = img_path.with_suffix(".txt")
                    if label_path.exists():
                        pairs.append((img_path, label_path))

    elif format == "voc":
        # Look for images with corresponding .xml annotations
        image_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
        ann_dir = input_dir / "Annotations"

        if ann_dir.exists():
            for img_path in input_dir.rglob("*"):
                if img_path.suffix.lower() in image_exts:
                    ann_path = ann_dir / (img_path.stem + ".xml")
                    if ann_path.exists():
                        pairs.append((img_path, ann_path))
        else:
            for img_path in input_dir.rglob("*"):
                if img_path.suffix.lower() in image_exts:
                    ann_path = img_path.with_suffix(".xml")
                    if ann_path.exists():
                        pairs.append((img_path, ann_path))

    elif format == "coco":
        # COCO uses single JSON file, find images referenced in it
        json_files = list(input_dir.glob("*.json"))
        if json_files:
            import json
            with open(json_files[0], 'r') as f:
                coco = json.load(f)

            img_map = {img['id']: img['file_name'] for img in coco['images']}

            for img_id, filename in img_map.items():
                img_path = input_dir / filename
                if img_path.exists():
                    pairs.append((img_path, json_files[0]))

    return pairs


def get_image_classes(label_path: Path, format: str, class_names: List[str]) -> List[int]:
    """Get class IDs present in an annotation."""
    classes = set()

    if format == "yolo":
        try:
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 1:
                        class_id = int(parts[0])
                        if class_id < len(class_names):
                            classes.add(class_id)
        except:
            pass

    elif format == "voc":
        try:
            import xml.etree.ElementTree as ET
            tree = ET.parse(label_path)
            root = tree.getroot()
            for obj in root.findall('object'):
                name = obj.find('name').text
                if name in class_names:
                    classes.add(class_names.index(name))
        except:
            pass

    return list(classes)


def stratified_split(pairs: List[Tuple[Path, Path]], class_names: List[str],
                    train_ratio: float, val_ratio: float, test_ratio: float,
                    seed: int) -> Dict[str, List[Tuple[Path, Path]]]:
    """Split pairs with stratification by class."""
    random.seed(seed)

    # Group by primary class (first class in annotation)
    class_groups = defaultdict(list)
    no_class = []

    for img_path, label_path in pairs:
        classes = get_image_classes(label_path, "yolo", class_names)  # Simplified
        if classes:
            primary_class = classes[0]
            class_groups[primary_class].append((img_path, label_path))
        else:
            no_class.append((img_path, label_path))

    # Split each class group
    train, val, test = [], [], []

    for class_id, group in class_groups.items():
        random.shuffle(group)
        n = len(group)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        train.extend(group[:n_train])
        val.extend(group[n_train:n_train + n_val])
        test.extend(group[n_train + n_val:])

    # Split no-class images
    random.shuffle(no_class)
    n = len(no_class)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train.extend(no_class[:n_train])
    val.extend(no_class[n_train:n_train + n_val])
    test.extend(no_class[n_train + n_val:])

    return {"train": train, "val": val, "test": test}


def random_split(pairs: List[Tuple[Path, Path]],
                train_ratio: float, val_ratio: float, test_ratio: float,
                seed: int) -> Dict[str, List[Tuple[Path, Path]]]:
    """Random split without stratification."""
    random.seed(seed)
    shuffled = pairs.copy()
    random.shuffle(shuffled)

    n = len(shuffled)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train:n_train + n_val],
        "test": shuffled[n_train + n_val:],
    }


def copy_files(pairs: List[Tuple[Path, Path]], output_dir: Path, split: str,
              format: str, copy: bool = True):
    """Copy/move files to split directory."""
    split_dir = output_dir / split
    images_dir = split_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    if format == "yolo":
        labels_dir = split_dir / "labels"
        labels_dir.mkdir(parents=True, exist_ok=True)

    elif format == "voc":
        ann_dir = split_dir / "Annotations"
        ann_dir.mkdir(parents=True, exist_ok=True)

    op = shutil.copy2 if copy else shutil.move

    for img_path, label_path in pairs:
        # Copy image
        dst_img = images_dir / img_path.name
        op(img_path, dst_img)

        # Copy label
        if format == "yolo":
            dst_label = labels_dir / label_path.name
            op(label_path, dst_label)
        elif format == "voc":
            dst_label = ann_dir / label_path.name
            op(label_path, dst_label)
        elif format == "coco":
            # COCO uses single JSON, handled separately
            pass


def create_dataset_yaml(output_dir: Path, class_names: List[str], splits: Dict):
    """Create dataset.yaml for training."""
    yaml_content = f"""# Dataset configuration for {output_dir.name}
path: {output_dir.resolve()}
train: train/images
val: val/images
test: test/images

nc: {len(class_names)}
names:
"""
    for i, name in enumerate(class_names):
        yaml_content += f"  {i}: {name}\n"

    yaml_path = output_dir / "dataset.yaml"
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)

    return yaml_path


def main():
    args = parse_args()

    setup_logging(level=args.log_level)
    logger = get_logger(__name__)

    # Validate splits
    total = args.train_split + args.val_split + args.test_split
    if abs(total - 1.0) > 0.001:
        logger.error(f"Split ratios must sum to 1.0, got {total}")
        return 1

    # Class names
    if args.classes:
        class_names = args.classes
    else:
        class_names = ["drone"]
        logger.warning("No classes provided, defaulting to ['drone']")

    input_dir = Path(args.input)
    output_dir = Path(args.output)

    if not input_dir.exists():
        logger.error(f"Input directory not found: {input_dir}")
        return 1

    logger.info("=" * 60)
    logger.info("Dataset Splitter")
    logger.info("=" * 60)
    logger.info(f"Input: {input_dir}")
    logger.info(f"Output: {output_dir}")
    logger.info(f"Splits: train={args.train_split:.1%}, val={args.val_split:.1%}, test={args.test_split:.1%}")
    logger.info(f"Format: {args.format}")
    logger.info(f"Classes: {class_names}")
    logger.info(f"Seed: {args.seed}")
    logger.info(f"Stratify: {args.stratify}")

    # Find image-label pairs
    logger.info("Finding image-label pairs...")
    pairs = find_image_label_pairs(input_dir, args.format)
    logger.info(f"Found {len(pairs)} pairs")

    if len(pairs) == 0:
        logger.error("No valid image-label pairs found!")
        return 1

    # Split
    if args.stratify and args.format in ["yolo", "voc"]:
        logger.info("Performing stratified split...")
        splits = stratified_split(pairs, class_names, args.train_split, args.val_split, args.test_split, args.seed)
    else:
        logger.info("Performing random split...")
        splits = random_split(pairs, args.train_split, args.val_split, args.test_split, args.seed)

    # Print split sizes
    for split_name, split_pairs in splits.items():
        logger.info(f"  {split_name}: {len(split_pairs)} images")

    if args.dry_run:
        logger.info("DRY RUN - no files copied")
        return 0

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Copy files
    for split_name, split_pairs in splits.items():
        logger.info(f"Copying {split_name} set...")
        copy_files(split_pairs, output_dir, split_name, args.format, args.copy)

    # Handle COCO format separately
    if args.format == "coco":
        # For COCO, we need to create separate JSON files per split
        # This is a simplified version - full implementation would filter annotations
        logger.warning("COCO format splitting not fully implemented - copying full annotations")
        for split_name in splits.keys():
            split_dir = output_dir / split_name
            ann_dir = split_dir / "annotations"
            ann_dir.mkdir(parents=True, exist_ok=True)
            # Would need to filter COCO JSON by image IDs

    # Create dataset.yaml
    yaml_path = create_dataset_yaml(output_dir, class_names, splits)
    logger.info(f"Created dataset.yaml: {yaml_path}")

    # Save split lists for reproducibility
    for split_name, split_pairs in splits.items():
        list_path = output_dir / f"{split_name}_images.txt"
        with open(list_path, 'w') as f:
            for img_path, _ in split_pairs:
                f.write(f"{img_path.name}\n")

    logger.info("Split complete!")
    return 0


if __name__ == "__main__":
    sys.exit(main())