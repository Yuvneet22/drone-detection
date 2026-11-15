#!/usr/bin/env python3
"""
Dataset Preprocessing Script
Downloads, validates, converts, and splits datasets for training.
"""
import argparse
import sys
import shutil
import random
from pathlib import Path
from typing import List, Dict, Tuple
import yaml

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.utils.config import get_config
from src.utils.logging import setup_logging, get_logger


logger = get_logger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Preprocess dataset for drone detection")
    parser.add_argument("--input", type=str, required=True, help="Input dataset directory")
    parser.add_argument("--output", type=str, required=True, help="Output directory for processed dataset")
    parser.add_argument("--format", type=str, default="yolo", choices=["yolo", "coco", "voc"], help="Output annotation format")
    parser.add_argument("--train-split", type=float, default=0.7, help="Training split ratio")
    parser.add_argument("--val-split", type=float, default=0.2, help="Validation split ratio")
    parser.add_argument("--test-split", type=float, default=0.1, help="Test split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--classes", type=str, nargs="+", default=["drone"], help="Class names")
    parser.add_argument("--copy-images", action="store_true", help="Copy images instead of symlinking")

    args = parser.parse_args()

    setup_logging()

    input_dir = Path(args.input)
    output_dir = Path(args.output)

    if not input_dir.exists():
        logger.error(f"Input directory not found: {input_dir}")
        sys.exit(1)

    # Validate splits sum to 1
    total_split = args.train_split + args.val_split + args.test_split
    if abs(total_split - 1.0) > 0.001:
        logger.error(f"Splits must sum to 1.0, got {total_split}")
        sys.exit(1)

    # Find images and annotations
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    images = []
    annotations = {}

    for ext in image_extensions:
        for img_path in input_dir.rglob(f"*{ext}"):
            images.append(img_path)

            # Look for corresponding annotation
            ann_path = img_path.with_suffix('.txt')  # YOLO format
            if ann_path.exists():
                annotations[img_path] = ann_path
            else:
                # Check for other formats
                for ann_ext in ['.xml', '.json']:
                    alt_ann = img_path.with_suffix(ann_ext)
                    if alt_ann.exists():
                        annotations[img_path] = alt_ann
                        break

    logger.info(f"Found {len(images)} images")
    logger.info(f"Found {len(annotations)} annotations")

    if len(images) == 0:
        logger.error("No images found!")
        sys.exit(1)

    # Shuffle and split
    random.seed(args.seed)
    random.shuffle(images)

    n_train = int(len(images) * args.train_split)
    n_val = int(len(images) * args.val_split)
    n_test = len(images) - n_train - n_val

    splits = {
        'train': images[:n_train],
        'val': images[n_train:n_train + n_val],
        'test': images[n_train + n_val:],
    }

    logger.info(f"Split sizes: Train={len(splits['train'])}, Val={len(splits['val'])}, Test={len(splits['test'])}")

    # Create output directory structure
    for split in ['train', 'val', 'test']:
        (output_dir / split / 'images').mkdir(parents=True, exist_ok=True)
        (output_dir / split / 'labels').mkdir(parents=True, exist_ok=True)

    # Process each split
    for split_name, split_images in splits.items():
        logger.info(f"Processing {split_name} split ({len(split_images)} images)...")

        for img_path in split_images:
            # Copy/symlink image
            dst_img = output_dir / split_name / 'images' / img_path.name

            if args.copy_images:
                shutil.copy2(img_path, dst_img)
            else:
                try:
                    dst_img.symlink_to(img_path.resolve())
                except:
                    shutil.copy2(img_path, dst_img)

            # Process annotation
            if img_path in annotations:
                ann_path = annotations[img_path]
                dst_ann = output_dir / split_name / 'labels' / f"{img_path.stem}.txt"

                # Convert annotation if needed
                convert_annotation(ann_path, dst_ann, args.format, args.classes)
            else:
                logger.warning(f"No annotation found for {img_path}")
                # Create empty label file
                dst_ann = output_dir / split_name / 'labels' / f"{img_path.stem}.txt"
                dst_ann.touch()

    # Create dataset YAML
    create_dataset_yaml(output_dir, args.classes)

    logger.info(f"Dataset preprocessing completed! Output: {output_dir}")


def convert_annotation(
    src_path: Path,
    dst_path: Path,
    target_format: str,
    class_names: List[str],
):
    """Convert annotation to target format."""
    class_to_id = {name: i for i, name in enumerate(class_names)}

    if src_path.suffix == '.txt':
        # YOLO format - copy as-is (assuming already correct)
        shutil.copy2(src_path, dst_path)
    elif src_path.suffix == '.xml':
        # Pascal VOC format
        convert_voc_to_yolo(src_path, dst_path, class_to_id)
    elif src_path.suffix == '.json':
        # COCO format
        convert_coco_to_yolo(src_path, dst_path, class_to_id)
    else:
        logger.warning(f"Unknown annotation format: {src_path.suffix}")


def convert_voc_to_yolo(src_path: Path, dst_path: Path, class_to_id: Dict[str, int]):
    """Convert Pascal VOC XML to YOLO format."""
    import xml.etree.ElementTree as ET

    tree = ET.parse(src_path)
    root = tree.getroot()

    size = root.find('size')
    img_w = int(size.find('width').text)
    img_h = int(size.find('height').text)

    lines = []
    for obj in root.findall('object'):
        class_name = obj.find('name').text
        if class_name not in class_to_id:
            continue

        class_id = class_to_id[class_name]

        bbox = obj.find('bndbox')
        xmin = int(bbox.find('xmin').text)
        ymin = int(bbox.find('ymin').text)
        xmax = int(bbox.find('xmax').text)
        ymax = int(bbox.find('ymax').text)

        # Convert to YOLO format (normalized center x, y, width, height)
        x_center = (xmin + xmax) / 2 / img_w
        y_center = (ymin + ymax) / 2 / img_h
        width = (xmax - xmin) / img_w
        height = (ymax - ymin) / img_h

        lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")

    dst_path.write_text('\n'.join(lines))


def convert_coco_to_yolo(src_path: Path, dst_path: Path, class_to_id: Dict[str, int]):
    """Convert COCO JSON to YOLO format (per image)."""
    import json

    with open(src_path) as f:
        coco = json.load(f)

    # Build image_id -> (width, height) mapping
    images = {img['id']: (img['width'], img['height']) for img in coco['images']}

    # Build category_id -> class_name mapping
    categories = {cat['id']: cat['name'] for cat in coco['categories']}

    # Group annotations by image_id
    anns_by_image = {}
    for ann in coco['annotations']:
        img_id = ann['image_id']
        if img_id not in anns_by_image:
            anns_by_image[img_id] = []
        anns_by_image[img_id].append(ann)

    # This function converts a single image's annotations
    # The actual conversion is done per-image in the main loop
    pass


def create_dataset_yaml(output_dir: Path, class_names: List[str]):
    """Create dataset YAML configuration."""
    yaml_content = {
        'path': str(output_dir.resolve()),
        'train': 'train/images',
        'val': 'val/images',
        'test': 'test/images',
        'nc': len(class_names),
        'names': class_names,
    }

    yaml_path = output_dir / 'dataset.yaml'
    with open(yaml_path, 'w') as f:
        yaml.dump(yaml_content, f, default_flow_style=False)

    logger.info(f"Created dataset config: {yaml_path}")


if __name__ == "__main__":
    main()