# Dataset Requirements and Setup Guide

## Overview

This document describes the dataset requirements, formats, and preparation pipeline for training and evaluating drone detection models in the Anti-Drone Detection System.

## Supported Datasets

### Public Datasets

| Dataset | Description | Images | Classes | Format | License |
|---------|-------------|--------|---------|--------|---------|
| **VisDrone** | Drone detection from aerial views | 10,000+ | 10 (drone, car, person, etc.) | VOC/YOLO | Academic |
| **UAV-DT** | UAV detection and tracking | 50,000+ | 5 (drone types) | COCO | Academic |
| **Anti-UAV** | Anti-UAV challenge dataset | 30,000+ | 1 (drone) | COCO | Challenge |
| **Drone vs Bird** | Drone/bird classification | 5,000+ | 2 (drone, bird) | YOLO | Academic |
| **Custom High-Altitude** | High-altitude drone imagery | Variable | 1+ (drone) | YOLO/COCO | Project |

### Recommended Dataset Combination

For robust high-altitude detection, combine:
1. **VisDrone** (diverse backgrounds, small objects)
2. **UAV-DT** (tracking annotations, multiple drone types)
3. **Custom high-altitude** (domain-specific conditions)
4. **Negative samples** (birds, planes, clouds, terrain)

## Dataset Format Requirements

### Directory Structure

```
dataset_root/
├── dataset.yaml              # Dataset configuration
├── train/
│   ├── images/               # Training images
│   └── labels/               # Training annotations (YOLO format)
├── val/
│   ├── images/               # Validation images
│   └── labels/               # Validation annotations
├── test/
│   ├── images/               # Test images
│   └── labels/               # Test annotations
└── classes.txt               # Class names (one per line)
```

### Dataset YAML Configuration

```yaml
# dataset.yaml
path: /absolute/path/to/dataset_root  # Dataset root directory
train: train/images                   # Training images (relative to path)
val: val/images                       # Validation images
test: test/images                     # Test images (optional)

# Number of classes
nc: 1

# Class names (order must match label indices)
names:
  0: drone

# Optional: Class frequencies for weighted loss
# class_weights: [1.0]

# Optional: Image size for training
# imgsz: 640
```

### Annotation Formats

#### 1. YOLO Format (Preferred)

**File**: `labels/{image_name}.txt`
```
# One line per object: class_id x_center y_center width height
# All values normalized to [0, 1]
0 0.5234 0.3456 0.0892 0.0671
0 0.7123 0.6543 0.0456 0.0345
```

**Requirements**:
- One `.txt` file per image
- Same filename as image (different extension)
- Class IDs: 0 to nc-1
- Coordinates: normalized (x_center, y_center, width, height)
- Space-separated values

#### 2. COCO Format

**File**: `annotations.json`
```json
{
  "images": [
    {"id": 1, "file_name": "img001.jpg", "width": 1920, "height": 1080}
  ],
  "annotations": [
    {
      "id": 1,
      "image_id": 1,
      "category_id": 1,
      "bbox": [100, 200, 50, 30],
      "area": 1500,
      "iscrowd": 0
    }
  ],
  "categories": [
    {"id": 1, "name": "drone", "supercategory": "vehicle"}
  ]
}
```

#### 3. Pascal VOC Format

**File**: `Annotations/{image_name}.xml`
```xml
<annotation>
  <folder>images</folder>
  <filename>img001.jpg</filename>
  <size>
    <width>1920</width>
    <height>1080</height>
    <depth>3</depth>
  </size>
  <object>
    <name>drone</name>
    <pose>Unspecified</pose>
    <truncated>0</truncated>
    <difficult>0</difficult>
    <bndbox>
      <xmin>100</xmin>
      <ymin>200</ymin>
      <xmax>150</xmax>
      <ymax>230</ymax>
    </bndbox>
  </object>
</annotation>
```

## Quality Requirements

### Image Quality
- **Resolution**: Minimum 640×480, Recommended 1920×1080+
- **Format**: JPEG, PNG, TIFF
- **Color Space**: RGB (3 channels)
- **Compression**: Minimal compression artifacts

### Annotation Quality
- **Tight Bounding Boxes**: Minimal background inclusion
- **Complete Coverage**: All visible drones annotated
- **Consistent Labeling**: Same class definitions throughout
- **Occlusion Handling**: Annotate partially visible drones
- **Small Object Handling**: Annotate drones < 32×32 pixels

### Class Balance
| Class | Minimum Images | Recommended | Notes |
|-------|---------------|-------------|-------|
| Drone | 1,000 | 5,000+ | Primary class |
| Background | 500 | 2,000+ | Negative samples |
| Other (optional) | 200 | 1,000+ | Birds, planes, etc. |

### Data Splits
| Split | Ratio | Purpose |
|-------|-------|---------|
| Train | 70% | Model training |
| Validation | 15% | Hyperparameter tuning, early stopping |
| Test | 15% | Final evaluation (held out) |

**Stratification**: Ensure class distribution similar across splits.

## Dataset Preparation Pipeline

### 1. Download Datasets

```bash
# VisDrone
python scripts/data/download_dataset.py --dataset visdrone --output data/raw/visdrone

# UAV-DT
python scripts/data/download_dataset.py --dataset uavdt --output data/raw/uavdt

# Custom (manual download)
# Place in data/raw/custom/
```

### 2. Validate Annotations

```bash
# Check annotation consistency
python scripts/data/validate_annotations.py \
  --input data/raw/visdrone \
  --format voc \
  --classes drone
```

### 3. Convert Formats

```bash
# Convert VOC to YOLO
python scripts/data/convert_annotations.py \
  --input data/raw/visdrone \
  --output data/processed/visdrone_yolo \
  --input-format voc \
  --output-format yolo \
  --classes drone
```

### 4. Split Dataset

```bash
# Split into train/val/test
python scripts/data/split_dataset.py \
  --input data/processed/visdrone_yolo \
  --output data/datasets/visdrone \
  --train-split 0.7 --val-split 0.2 --test-split 0.1 \
  --seed 42
```

### 5. Verify Dataset

```bash
# Check dataset statistics
python scripts/data/analyze_dataset.py \
  --data data/datasets/visdrone/dataset.yaml
```

### 6. Augmentation Preview

```bash
# Visualize augmentation pipeline
python scripts/data/preview_augmentation.py \
  --data data/datasets/visdrone/dataset.yaml \
  --model yolo \
  --num-samples 10
```

## Augmentation Strategy

### Training Augmentations (Albumentations)

```yaml
# configs/training/augmentation.yaml
augmentation:
  # Geometric
  - RandomRotate90: {p: 0.5}
  - Flip: {p: 0.5}
  - Transpose: {p: 0.3}
  - RandomResizedCrop: {height: 640, width: 640, scale: [0.8, 1.0], p: 0.5}
  
  # Photometric
  - HueSaturationValue: {hue_shift_limit: 20, sat_shift_limit: 30, val_shift_limit: 20, p: 0.5}
  - RandomBrightnessContrast: {brightness_limit: 0.2, contrast_limit: 0.2, p: 0.5}
  - CLAHE: {clip_limit: 4.0, p: 0.3}
  
  # Weather (critical for high-altitude)
  - RandomFog: {fog_coef_range: [0.1, 0.5], p: 0.3}
  - RandomRain: {slant_range: [-10, 10], drop_length: 20, p: 0.2}
  - RandomShadow: {shadow_roi: [0, 0.5, 1, 1], p: 0.3}
  - RandomSunFlare: {flare_roi: [0, 0, 1, 0.5], p: 0.2}
  
  # Noise
  - GaussNoise: {var_limit: [10, 50], p: 0.3}
  - MultiplicativeNoise: {multiplier: [0.9, 1.1], p: 0.2}
  - ISONoise: {color_shift: [0.01, 0.05], intensity: [0.1, 0.5], p: 0.2}
  
  # Advanced (YOLO-specific)
  - Mosaic: {p: 1.0}        # 4-image mosaic
  - MixUp: {p: 0.1}         # Image mixing
  - CopyPaste: {p: 0.3}     # Copy-paste objects
```

### Per-Model Augmentation Tuning

| Model | Mosaic | MixUp | CopyPaste | Photometric | Weather |
|-------|--------|-------|-----------|-------------|---------|
| YOLO | 1.0 | 0.1 | 0.3 | High | High |
| Faster R-CNN | 0.0 | 0.0 | 0.0 | Medium | Medium |
| SSD | 0.5 | 0.05 | 0.1 | Medium | Low |
| RetinaNet | 0.5 | 0.1 | 0.2 | High | High |

## High-Altitude Specific Considerations

### Environmental Conditions to Simulate

1. **Low Temperature**: Reduced sensor performance, battery effects
2. **Low Pressure**: Optical distortion, sensor calibration drift
3. **High Wind**: Motion blur, camera vibration
4. **Snow/Fog/Clouds**: Reduced visibility, false positives
5. **Strong UV**: Sensor noise, color shift
6. **Terrain Clutter**: Mountains, rocks, vegetation confusion

### Recommended Augmentation for High-Altitude

```python
# Additional high-altitude specific augmentations
high_altitude_aug = [
    # Atmospheric effects
    A.RandomFog(p=0.4),
    A.RandomRain(p=0.3),
    A.RandomSnow(p=0.2),
    A.RandomSunFlare(p=0.3),
    
    # Optical effects
    A.GaussianBlur(blur_limit=3, p=0.2),
    A.MotionBlur(blur_limit=5, p=0.2),
    A.OpticalDistortion(distort_limit=0.05, p=0.2),
    
    # Lighting
    A.RandomGamma(gamma_limit=(80, 120), p=0.3),
    A.CLAHE(clip_limit=4.0, p=0.3),
    
    # Noise
    A.GaussNoise(var_limit=(10, 100), p=0.3),
    A.ISONoise(intensity=(0.1, 0.5), p=0.2),
]
```

## Dataset Versioning

### Version Control
```
data/
├── datasets/
│   ├── visdrone_v1.0/          # Original VisDrone
│   ├── visdrone_v1.1/          # With hard negative mining
│   ├── custom_high_alt_v1.0/   # First custom collection
│   └── combined_v1.0/          # Merged dataset
├── metadata/
│   ├── visdrone_v1.0.json      # Dataset metadata
│   └── combined_v1.0.json
└── splits/
    ├── train_v1.0.txt          # Image lists for reproducibility
    ├── val_v1.0.txt
    └── test_v1.0.txt
```

### Metadata Schema
```json
{
  "dataset_name": "combined_high_altitude",
  "version": "1.0",
  "created": "2026-11-14",
  "source_datasets": [
    {"name": "visdrone", "version": "1.0", "weight": 0.4},
    {"name": "uavdt", "version": "1.0", "weight": 0.3},
    {"name": "custom_high_alt", "version": "1.0", "weight": 0.3}
  ],
  "splits": {
    "train": 12500,
    "val": 2500,
    "test": 2500
  },
  "classes": ["drone"],
  "augmentation": "high_altitude_v1",
  "checksum": "sha256:..."
}
```

## Annotation Tools

### Recommended Tools
1. **LabelImg** - Simple, supports YOLO/VOC
2. **CVAT** - Web-based, team collaboration, supports all formats
3. **Label Studio** - ML-assisted, active learning
4. **Roboflow** - Cloud-based, format conversion, augmentation

### Annotation Guidelines

1. **Box Tightness**: Box should tightly enclose the drone
2. **Partial Visibility**: Annotate if > 30% visible
3. **Occlusion**: Mark `difficult=1` if > 50% occluded
4. **Size Threshold**: Annotate all drones > 10×10 pixels
5. **Multiple Drones**: Separate box for each drone
6. **Non-Drone Objects**: Don't annotate birds, planes, etc. (unless multi-class)

### Quality Assurance

```bash
# Inter-annotator agreement
python scripts/data/compute_iou_agreement.py \
  --annotations annotator1/ annotator2/ \
  --output agreement_report.json

# Annotation consistency check
python scripts/data/check_annotation_consistency.py \
  --data data/datasets/combined_v1.0 \
  --checks all
```

## Dataset Statistics Targets

| Metric | Target | Description |
|--------|--------|-------------|
| Total Images | 15,000+ | Combined dataset |
| Drone Instances | 25,000+ | Total annotations |
| Avg Drones/Image | 1.5+ | Density |
| Small Drones (<32px) | 30%+ | High-altitude relevance |
| Occluded Drones | 20%+ | Realistic conditions |
| Weather Diversity | 5+ types | Clear, cloudy, fog, rain, snow |
| Background Diversity | 10+ types | Urban, rural, mountain, water |
| Aspect Ratios | 0.5-2.0 | Drone orientation variety |

## Next Steps

After dataset preparation:
1. Review [Training Pipeline](../training/training_pipeline.md)
2. Configure [Model Hyperparameters](../training/hyperparameter_guide.md)
3. Start [Training](../execution/run_training.md)