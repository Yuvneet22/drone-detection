#!/usr/bin/env python3
"""
Augmentation Preview Script for Anti-Drone Detection System
Visualize augmentation pipeline effects on sample images.
"""

import argparse
import sys
import cv2
import numpy as np
from pathlib import Path
from typing import List

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from src.utils.config import get_config
from src.utils.logging import setup_logging, get_logger


def parse_args():
    parser = argparse.ArgumentParser(description="Preview augmentation pipeline")

    parser.add_argument("--data", type=str, required=True,
                       help="Path to dataset.yaml or images directory")
    parser.add_argument("--model", type=str, default="yolo",
                       choices=["yolo", "faster_rcnn", "ssd", "retinanet"],
                       help="Model type (for model-specific augmentations)")
    parser.add_argument("--model-name", type=str, default="yolo11n",
                       help="Model name for config")
    parser.add_argument("--num-samples", type=int, default=20,
                       help="Number of sample images to preview")
    parser.add_argument("--output", type=str, default="augmentation_preview",
                       help="Output directory")
    parser.add_argument("--aug-profile", type=str, default="default",
                       choices=["default", "light", "medium", "heavy", "high_altitude"],
                       help="Augmentation profile")
    parser.add_argument("--grid-size", type=int, default=4,
                       help="Grid size for preview (N x N)")
    parser.add_argument("--save-individual", action="store_true", default=False,
                       help="Save individual augmented images")

    parser.add_argument("--log-level", type=str, default="INFO",
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    return parser.parse_args()


def get_augmentation_transforms(model: str, model_name: str, profile: str):
    """Get augmentation transforms for model and profile."""
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    config = get_config()
    model_config = config.get_model_config(model_name)
    aug_config = model_config.get('augmentation', {})

    # Base transforms
    transforms = []

    if profile == "light":
        transforms = [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.1),
        ]
    elif profile == "medium":
        transforms = [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.1),
            A.RandomRotate90(p=0.3),
            A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1, p=0.5),
            A.RandomResizedCrop(height=640, width=640, scale=(0.8, 1.0), ratio=(0.8, 1.2), p=0.5),
        ]
    elif profile == "heavy":
        transforms = [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.2),
            A.RandomRotate90(p=0.5),
            A.Transpose(p=0.3),
            A.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.2, p=0.6),
            A.RandomResizedCrop(height=640, width=640, scale=(0.5, 1.0), ratio=(0.5, 2.0), p=0.5),
            A.RandomRotation(limit=30, p=0.5),
            A.Affine(translate_percent=0.1, scale=(0.9, 1.1), p=0.5),
            A.GaussianBlur(blur_limit=3, p=0.3),
            A.GaussNoise(var_limit=(10, 50), p=0.3),
        ]
    elif profile == "high_altitude":
        transforms = [
            # Geometric
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.2),
            A.RandomRotate90(p=0.5),
            A.RandomResizedCrop(height=640, width=640, scale=(0.5, 1.0), p=0.5),

            # Atmospheric/Weather (critical for high-altitude)
            A.RandomFog(fog_coef_lower=0.1, fog_coef_upper=0.5, alpha_coef=0.2, p=0.4),
            A.RandomRain(slant_lower=-10, slant_upper=10, drop_length=20, p=0.3),
            A.RandomSnow(snow_point_lower=0.1, snow_point_upper=0.3, brightness_coeff=2.5, p=0.2),
            A.RandomSunFlare(flare_roi=(0, 0, 1, 0.5), angle_lower=0, angle_upper=1, p=0.3),

            # Optical effects
            A.GaussianBlur(blur_limit=3, p=0.2),
            A.MotionBlur(blur_limit=5, p=0.2),
            A.OpticalDistortion(distort_limit=0.05, p=0.2),

            # Lighting/Color
            A.RandomGamma(gamma_limit=(80, 120), p=0.3),
            A.CLAHE(clip_limit=4.0, p=0.3),
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.5),
            A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.5),

            # Noise
            A.GaussNoise(var_limit=(10, 100), p=0.3),
            A.ISONoise(intensity=(0.1, 0.5), p=0.2),
        ]
    else:  # default - use model config
        transforms = []
        if aug_config.get('fliplr', 0) > 0:
            transforms.append(A.HorizontalFlip(p=aug_config['fliplr']))
        if aug_config.get('flipud', 0) > 0:
            transforms.append(A.VerticalFlip(p=aug_config['flipud']))
        if aug_config.get('degrees', 0) > 0:
            transforms.append(A.RandomRotation(limit=aug_config['degrees'], p=0.5))
        if aug_config.get('translate', 0) > 0:
            transforms.append(A.Affine(translate_percent=aug_config['translate'], p=0.5))
        if aug_config.get('scale', 0) > 0:
            transforms.append(A.RandomResizedCrop(height=640, width=640, scale=(1-aug_config['scale'], 1.0), p=0.5))
        if aug_config.get('hsv_h', 0) > 0 or aug_config.get('hsv_s', 0) > 0 or aug_config.get('hsv_v', 0) > 0:
            transforms.append(A.HueSaturationValue(
                hue_shift_limit=int(aug_config.get('hsv_h', 0) * 180),
                sat_shift_limit=int(aug_config.get('hsv_s', 0) * 255),
                val_shift_limit=int(aug_config.get('hsv_v', 0) * 255),
                p=0.5
            ))
        if aug_config.get('mosaic', 0) > 0:
            # Mosaic is handled by YOLO internally, not in albumentations
            pass

    # Always add normalize and ToTensor
    transforms.extend([
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])

    return A.Compose(transforms, bbox_params=A.BboxParams(
        format='yolo', label_fields=['class_labels']
    ))


def load_sample_images(data_path: Path, num_samples: int) -> List[np.ndarray]:
    """Load sample images from dataset."""
    image_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}

    # Find images
    if data_path.is_file() and data_path.suffix in ['.yaml', '.yml']:
        # Parse dataset.yaml
        import yaml
        with open(data_path, 'r') as f:
            config = yaml.safe_load(f)

        base = data_path.parent if config.get('path', '.') == '.' else Path(config['path'])
        train_dir = base / config.get('train', 'train/images')
    else:
        train_dir = data_path

    image_files = []
    for ext in image_exts:
        image_files.extend(train_dir.rglob(f"*{ext}"))

    image_files = sorted(image_files)[:num_samples]

    images = []
    for img_path in image_files:
        img = cv2.imread(str(img_path))
        if img is not None:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            images.append(img)

    return images


def load_sample_annotations(data_path: Path, image_names: List[str]) -> List[List]:
    """Load YOLO format annotations for sample images."""
    labels_dir = data_path / "labels"
    if not labels_dir.exists():
        # Try parent
        labels_dir = data_path.parent / "labels"

    annotations = []
    for img_name in image_names:
        label_path = labels_dir / (Path(img_name).stem + ".txt")
        boxes = []
        if label_path.exists():
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        boxes.append([float(p) for p in parts])
        annotations.append(boxes)

    return annotations


def apply_augmentation(transform, image: np.ndarray, bboxes: List[List]) -> Tuple[np.ndarray, List]:
    """Apply augmentation to image and bboxes."""
    # Convert bboxes to albumentations format
    aug_bboxes = []
    class_labels = []

    for box in bboxes:
        class_id, x_center, y_center, width, height = box
        aug_bboxes.append([x_center, y_center, width, height])
        class_labels.append(int(class_id))

    try:
        augmented = transform(image=image, bboxes=aug_bboxes, class_labels=class_labels)
        aug_image = augmented['image']
        aug_bboxes = augmented['bboxes']
        aug_labels = augmented['class_labels']

        # Convert back
        result_boxes = []
        for bbox, label in zip(aug_bboxes, aug_labels):
            x_center, y_center, width, height = bbox
            result_boxes.append([label, x_center, y_center, width, height])

        # Convert tensor back to numpy for visualization
        if hasattr(aug_image, 'numpy'):
            aug_image = aug_image.numpy()
            aug_image = np.transpose(aug_image, (1, 2, 0))
            # Denormalize
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            aug_image = (aug_image * std + mean) * 255
            aug_image = np.clip(aug_image, 0, 255).astype(np.uint8)

        return aug_image, result_boxes
    except Exception as e:
        print(f"Augmentation failed: {e}")
        return image, bboxes


def draw_bboxes(image: np.ndarray, bboxes: List[List], class_names: List[str] = None) -> np.ndarray:
    """Draw bounding boxes on image."""
    vis = image.copy()
    h, w = vis.shape[:2]

    colors = [
        (0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0),
        (255, 0, 255), (0, 255, 255), (128, 0, 128), (255, 165, 0),
    ]

    for box in bboxes:
        class_id, x_center, y_center, width, height = box

        # Convert normalized to pixel
        x1 = int((x_center - width / 2) * w)
        y1 = int((y_center - height / 2) * h)
        x2 = int((x_center + width / 2) * w)
        y2 = int((y_center + height / 2) * h)

        # Clamp
        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(0, min(w - 1, x2))
        y2 = max(0, min(h - 1, y2))

        color = colors[class_id % len(colors)]
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

        if class_names and class_id < len(class_names):
            label = class_names[class_id]
        else:
            label = f"class_{class_id}"

        cv2.putText(vis, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    return vis


def create_preview_grid(images: List[np.ndarray], grid_size: int) -> np.ndarray:
    """Create grid of images."""
    if not images:
        return np.zeros((640, 640, 3), dtype=np.uint8)

    # Resize all to same size
    target_size = images[0].shape[:2]
    resized = [cv2.resize(img, (target_size[1], target_size[0])) for img in images]

    # Create grid
    rows = []
    for i in range(0, len(resized), grid_size):
        row_imgs = resized[i:i + grid_size]
        # Pad if needed
        while len(row_imgs) < grid_size:
            row_imgs.append(np.zeros_like(row_imgs[0]))
        row = np.hstack(row_imgs)
        rows.append(row)

    # Pad rows
    while len(rows) < grid_size:
        rows.append(np.zeros_like(rows[0]))

    grid = np.vstack(rows[:grid_size])
    return grid


def main():
    args = parse_args()

    setup_logging(level=args.log_level)
    logger = get_logger(__name__)

    data_path = Path(args.data)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("Augmentation Preview")
    logger.info("=" * 60)
    logger.info(f"Data: {data_path}")
    logger.info(f"Model: {args.model} ({args.model_name})")
    logger.info(f"Profile: {args.aug_profile}")
    logger.info(f"Samples: {args.num_samples}")
    logger.info(f"Output: {output_dir}")

    # Load sample images
    logger.info("Loading sample images...")
    images = load_sample_images(data_path, args.num_samples)

    if not images:
        logger.error("No images found!")
        return 1

    logger.info(f"Loaded {len(images)} images")

    # Load annotations if available
    image_names = [f"sample_{i}.jpg" for i in range(len(images))]
    annotations = load_sample_annotations(data_path, image_names)

    # Get transforms
    transform = get_augmentation_transforms(args.model, args.model_name, args.aug_profile)

    # Generate previews
    logger.info("Generating augmentation previews...")

    all_previews = []

    for i, (image, ann) in enumerate(zip(images, annotations)):
        # Original with bboxes
        orig_vis = draw_bboxes(image, ann)
        all_previews.append(orig_vis)

        # Augmented versions
        for j in range(args.grid_size - 1):
            aug_image, aug_bboxes = apply_augmentation(transform, image, ann)
            aug_vis = draw_bboxes(aug_image, aug_bboxes)
            all_previews.append(aug_vis)

            if args.save_individual:
                cv2.imwrite(
                    str(output_dir / f"sample_{i}_aug_{j}.jpg"),
                    cv2.cvtColor(aug_vis, cv2.COLOR_RGB2BGR)
                )

    # Create grid
    grid = create_preview_grid(all_previews, args.grid_size)

    # Save grid
    grid_path = output_dir / "augmentation_grid.jpg"
    cv2.imwrite(str(grid_path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    logger.info(f"Preview grid saved to {grid_path}")

    # Also save individual originals
    for i, image in enumerate(images):
        orig_path = output_dir / f"original_{i}.jpg"
        cv2.imwrite(str(orig_path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))

    logger.info("Preview generation complete!")
    return 0


if __name__ == "__main__":
    sys.exit(main())