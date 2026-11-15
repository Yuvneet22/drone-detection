# Training Pipeline Documentation

## Overview

This document describes the complete training pipeline for all supported detection models (YOLO, Faster R-CNN, SSD, RetinaNet) in the Anti-Drone Detection System.

## Pipeline Stages

```
┌─────────────────────────────────────────────────────────────────────────────┐
                            TRAINING PIPELINE
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐   │
│  │   STAGE 1    │──▶│   STAGE 2    │──▶│   STAGE 3    │──▶│   STAGE 4    │   │
│  │ Data Prep    │   │ Augmentation │   │  Training    │   │ Validation   │   │
│  └──────────────┘   └──────────────┘   └──────────────┘   └──────────────┘   │
│         │                │                │                │                  │
│  ┌──────▼──────┐  ┌─────▼─────┐  ┌──────▼──────┐  ┌─────▼─────┐            │
│  │ - Download  │  │ - Geometric│  │ - Distributed│  │ - COCO mAP │            │
│  │ - Validate  │  │ - Photometric│ │ - Mixed Prec.│  │ - Per-class│            │
│  │ - Convert   │  │ - Advanced │  │ - Checkpoint │  │ - Visualize│            │
│  │ - Split     │  │ - Weather  │  │ - Logging    │  │ - Error Ana│            │
│  └─────────────┘  └───────────┘  └──────────────┘  └───────────┘            │
│                                                                             │
│  ┌──────────────┐                                                          │
│  │   STAGE 5    │                                                          │
│  │   Export     │                                                          │
│  └──────────────┘                                                          │
│         │                                                                  │
│  ┌──────▼──────┐                                                           │
│  │ - ONNX      │                                                           │
│  │ - TensorRT  │                                                           │
│  │ - Quantize  │                                                           │
│  │ - Validate  │                                                           │
│  └─────────────┘                                                           │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Stage 1: Data Preparation

### Dataset Requirements
See [Dataset Requirements](../dataset_setup/dataset_requirements.md) for full details.

### Quick Start
```bash
# 1. Download public datasets
python scripts/data/download_dataset.py --dataset visdrone --output data/raw/visdrone
python scripts/data/download_dataset.py --dataset uavdt --output data/raw/uavdt

# 2. Convert to unified format (YOLO)
python scripts/data/convert_annotations.py \
  --input data/raw/visdrone \
  --output data/processed/visdrone_yolo \
  --input-format voc --output-format yolo

# 3. Split dataset
python scripts/data/split_dataset.py \
  --input data/processed/visdrone_yolo \
  --output data/datasets/visdrone \
  --train-split 0.7 --val-split 0.2 --test-split 0.1

# 4. Verify
python scripts/data/analyze_dataset.py --data data/datasets/visdrone/dataset.yaml
```

### Dataset YAML for Training
```yaml
# data/datasets/visdrone/dataset.yaml
path: /absolute/path/to/data/datasets/visdrone
train: train/images
val: val/images
test: test/images

nc: 1
names:
  0: drone
```

## Stage 2: Augmentation

### Configuration
Each model has optimized augmentation in `configs/model/{model}.yaml`:

```yaml
# YOLO (configs/model/yolo.yaml)
augmentation:
  hsv_h: 0.015
  hsv_s: 0.7
  hsv_v: 0.4
  degrees: 0.0
  translate: 0.1
  scale: 0.5
  shear: 0.0
  perspective: 0.0
  flipud: 0.0
  fliplr: 0.5
  mosaic: 1.0
  mixup: 0.1
  copy_paste: 0.0

# Faster R-CNN (configs/model/faster_rcnn.yaml)
augmentation:
  # Uses torchvision default + custom
  random_horizontal_flip: 0.5
  random_vertical_flip: 0.1
  color_jitter: 0.3
  random_crop: 0.5
```

### High-Altitude Augmentation Profile
```bash
# Enable high-altitude specific augmentations
python scripts/training/train_yolo.py \
  --data data/datasets/combined/dataset.yaml \
  --aug-profile high_altitude \
  --epochs 100
```

### Preview Augmentations
```bash
# Visualize augmentation pipeline
python scripts/data/preview_augmentation.py \
  --data data/datasets/visdrone/dataset.yaml \
  --model yolo \
  --num-samples 20 \
  --output augmentation_preview/
```

## Stage 3: Training

### Unified Training Interface

All models support a consistent training API:

```python
from src.detection.base import ModelFactory
from src.utils.config import get_config

config = get_config()
model_config = config.get_model_config('yolo11n')

detector = ModelFactory.create('yolo', 'yolo11n', model_config)
detector.load_model()  # Load pretrained weights

results = detector.train(
    data_yaml='data/datasets/visdrone/dataset.yaml',
    epochs=100,
    batch_size=16,
    imgsz=640,
    device='auto',
    project='drone_detection',
    name='yolo11n_visdrone',
)
```

### Model-Specific Training Scripts

#### YOLO Training
```bash
# Basic training
python scripts/training/train_yolo.py \
  --data data/datasets/visdrone/dataset.yaml \
  --model yolo11n \
  --epochs 100 \
  --batch-size 16 \
  --imgsz 640

# Advanced options
python scripts/training/train_yolo.py \
  --data data/datasets/combined/dataset.yaml \
  --model yolo11m \
  --epochs 200 \
  --batch-size 32 \
  --imgsz 640 \
  --device cuda:0 \
  --weights models/yolo/weights/yolo11m_pretrained.pt \
  --project drone_detection \
  --name yolo11m_combined_v1 \
  --resume
```

#### Faster R-CNN Training
```bash
python scripts/training/train_faster_rcnn.py \
  --data data/datasets/visdrone \
  --epochs 50 \
  --batch-size 4 \
  --lr 0.005 \
  --backbone resnet50 \
  --freeze-backbone 0
```

#### SSD Training
```bash
python scripts/training/train_ssd.py \
  --data data/datasets/visdrone \
  --epochs 50 \
  --batch-size 8 \
  --lr 0.001 \
  --backbone vgg16
```

#### RetinaNet Training
```bash
python scripts/training/train_retinanet.py \
  --data data/datasets/visdrone \
  --epochs 50 \
  --batch-size 8 \
  --lr 0.005 \
  --backbone resnet50 \
  --focal-alpha 0.25 \
  --focal-gamma 2.0
```

#### Train All Models
```bash
# Sequential training of all models
python scripts/training/train_all.py \
  --dataset visdrone \
  --models yolo11n,yolo11s,faster_rcnn_r50,ssd_vgg16,retinanet_r50 \
  --epochs 100 \
  --gpus 0,1
```

### Training Configuration

#### Common Parameters
| Parameter | YOLO | Faster R-CNN | SSD | RetinaNet |
|-----------|------|--------------|-----|-----------|
| Epochs | 100-200 | 50-100 | 50-100 | 50-100 |
| Batch Size | 16-64 | 4-8 | 8-16 | 8-16 |
| Learning Rate | 0.01 (SGD) | 0.005 (SGD) | 0.001 (SGD) | 0.005 (SGD) |
| Optimizer | SGD/AdamW | SGD | SGD | SGD |
| LR Scheduler | Cosine | Step | Multistep | Multistep |
| Weight Decay | 0.0005 | 0.0005 | 0.0005 | 0.0005 |
| Mixed Precision | ✓ | ✓ | ✓ | ✓ |

#### Distributed Training
```bash
# Multi-GPU with torchrun
torchrun --nproc_per_node=4 scripts/training/train_yolo.py \
  --data data/datasets/visdrone/dataset.yaml \
  --model yolo11m \
  --batch-size 64 \
  --epochs 100

# Multi-node (requires init_method)
torchrun --nnodes=2 --nproc_per_node=4 \
  --rdzv_id=train --rdzv_backend=c10d \
  --rdzv_endpoint=node1:29500 \
  scripts/training/train_yolo.py ...
```

### Checkpointing

#### Automatic Checkpointing
```yaml
# configs/training/training_pipeline.yaml
checkpointing:
  save_best: true              # Save best mAP model
  save_last: true              # Save last epoch
  save_period: 10              # Save every N epochs
  max_keep: 5                  # Maximum checkpoints to keep
  metric: "mAP50"              # Metric for best model
  mode: "max"                  # Maximize metric
```

#### Resume Training
```bash
# Resume from last checkpoint
python scripts/training/train_yolo.py \
  --data data/datasets/visdrone/dataset.yaml \
  --model yolo11n \
  --resume

# Resume from specific checkpoint
python scripts/training/train_yolo.py \
  --data data/datasets/visdrone/dataset.yaml \
  --model yolo11n \
  --weights runs/train/yolo11n_visdrone/weights/last.pt
```

### Logging

#### TensorBoard
```bash
# Start TensorBoard
tensorboard --logdir runs/train --port 6006

# View at http://localhost:6006
```

#### Weights & Biases
```bash
# Login
wandb login

# Training with W&B
python scripts/training/train_yolo.py \
  --data data/datasets/visdrone/dataset.yaml \
  --model yolo11n \
  --wandb-project drone-detection \
  --wandb-entity your-team
```

#### CSV Logs
```
runs/train/yolo11n_visdrone/
├── weights/
│   ├── best.pt
│   └── last.pt
├── results.csv          # Per-epoch metrics
├── opt.yaml             # Training config
└── args.yaml            # Command args
```

## Stage 4: Validation

### Validation During Training
```yaml
# configs/model/yolo.yaml
validation:
  batch_size: 32
  imgsz: 640
  conf_thres: 0.001
  iou_thres: 0.6
  max_det: 300
  save_json: true
  save_hybrid: false
```

### Post-Training Evaluation
```bash
# Evaluate on validation set
python scripts/evaluation/evaluate_model.py \
  --model yolo11n \
  --weights runs/train/yolo11n_visdrone/weights/best.pt \
  --data data/datasets/visdrone/dataset.yaml \
  --split val

# Evaluate on test set
python scripts/evaluation/evaluate_model.py \
  --model yolo11n \
  --weights runs/train/yolo11n_visdrone/weights/best.pt \
  --data data/datasets/visdrone/dataset.yaml \
  --split test \
  --save-predictions
```

### Evaluation Metrics

| Metric | Description | Target |
|--------|-------------|--------|
| mAP@0.5 | Mean Average Precision at IoU=0.5 | ≥ 0.85 |
| mAP@0.5:0.95 | COCO-style mAP | ≥ 0.55 |
| Precision | TP / (TP + FP) | ≥ 0.80 |
| Recall | TP / (TP + FN) | ≥ 0.80 |
| F1-Score | 2×P×R/(P+R) | ≥ 0.80 |
| Inference Time | ms per image | ≤ 33ms (30 FPS) |

### Visualization
```bash
# Generate validation visualizations
python scripts/evaluation/visualize_predictions.py \
  --model yolo11n \
  --weights runs/train/yolo11n_visdrone/weights/best.pt \
  --data data/datasets/visdrone/dataset.yaml \
  --split val \
  --num-samples 50 \
  --output validation_viz/
```

Outputs:
- Prediction images with GT and Pred boxes
- Confusion matrix
- PR curves per class
- Error analysis (FP/FN visualization)

## Stage 5: Export

### Export Formats

| Format | Use Case | Command |
|--------|----------|---------|
| ONNX | Cross-platform inference | `--format onnx` |
| TorchScript | PyTorch deployment | `--format torchscript` |
| TensorRT | NVIDIA GPU optimization | `--format engine` |
| CoreML | iOS/macOS deployment | `--format coreml` |
| TFLite | Mobile/Edge TPU | `--format tflite` |
| TF SavedModel | TensorFlow Serving | `--format saved_model` |

### Export Commands

#### YOLO Export
```bash
# ONNX (recommended)
python scripts/inference/export_onnx.py \
  --model yolo11n \
  --weights runs/train/yolo11n_visdrone/weights/best.pt \
  --format onnx \
  --imgsz 640 \
  --half \
  --simplify \
  --output models/yolo/weights/yolo11n.onnx

# TensorRT (Jetson)
python scripts/inference/export_onnx.py \
  --model yolo11n \
  --weights runs/train/yolo11n_visdrone/weights/best.pt \
  --format engine \
  --imgsz 640 \
  --half \
  --output models/yolo/weights/yolo11n.engine
```

#### Faster R-CNN Export
```bash
python scripts/inference/export_onnx.py \
  --model faster_rcnn_r50 \
  --weights models/faster_rcnn/weights/best.pth \
  --format onnx \
  --imgsz 640 \
  --output models/faster_rcnn/weights/faster_rcnn_r50.onnx
```

### Quantization

#### FP16 (Half Precision)
```bash
# Enable during export
python scripts/inference/export_onnx.py \
  --model yolo11n \
  --weights runs/train/yolo11n_visdrone/weights/best.pt \
  --format onnx \
  --half
```

#### INT8 (Post-Training Quantization)
```bash
# Requires calibration dataset
python scripts/inference/quantize_int8.py \
  --model yolo11n \
  --onnx models/yolo/weights/yolo11n.onnx \
  --calib-data data/datasets/visdrone/train/images \
  --output models/yolo/weights/yolo11n_int8.onnx
```

### Export Validation
```bash
# Verify numerical equivalence
python scripts/inference/validate_export.py \
  --original runs/train/yolo11n_visdrone/weights/best.pt \
  --exported models/yolo/weights/yolo11n.onnx \
  --data data/datasets/visdrone/val/images \
  --tolerance 1e-3
```

## Hyperparameter Tuning

### Optuna Integration
```bash
# Run hyperparameter search
python scripts/training/hyperparameter_tuning.py \
  --model yolo11n \
  --data data/datasets/visdrone/dataset.yaml \
  --trials 50 \
  --epochs 30 \
  --study-name yolo11n_hpo
```

### Search Space
```yaml
# configs/training/hyperparameters.yaml
search_space:
  learning_rate: [1e-4, 1e-2]      # log-uniform
  batch_size: [8, 16, 32, 64]      # categorical
  weight_decay: [1e-5, 1e-3]       # log-uniform
  mosaic: [0.0, 1.0]               # categorical
  mixup: [0.0, 0.3]                # uniform
  degrees: [0, 45]                 # uniform
  translate: [0, 0.2]              # uniform
  scale: [0.3, 0.9]                # uniform
```

### Best Practices

1. **Start Small**: Quick runs (5-10 epochs) for architecture selection
2. **Progressive Resizing**: Train at 320→640→1280
3. **Freeze Backbone**: For Faster R-CNN/RetinaNet with limited data
4. **Mixed Precision**: Always enable for modern GPUs
5. **Gradient Accumulation**: For large effective batch sizes
6. **Early Stopping**: Patience 20-50 epochs
7. **EMA**: Exponential Moving Average for final model

## Monitoring Training

### Key Metrics to Watch
```
Epoch | Train Loss | Val mAP50 | Val mAP50-95 | LR      | Time
------|------------|-----------|--------------|---------|------
1     | 4.23       | 0.12      | 0.05         | 0.010   | 45s
10    | 1.87       | 0.56      | 0.32         | 0.008   | 42s
50    | 0.98       | 0.81      | 0.51         | 0.002   | 40s
100   | 0.76       | 0.85      | 0.55         | 0.0005  | 38s
```

### Warning Signs
| Sign | Cause | Action |
|------|-------|--------|
| Loss not decreasing | LR too high | Reduce LR, check data |
| Val mAP plateauing | Overfitting | Increase augmentation, reduce model |
| Val mAP decreasing | Overfitting | Early stopping, regularization |
| NaN loss | Numerical instability | Reduce LR, check annotations |
| GPU OOM | Batch too large | Reduce batch, use gradient accumulation |

## Troubleshooting

### Common Issues

| Issue | Solution |
|-------|----------|
| CUDA OOM | Reduce batch size, enable gradient accumulation |
| Slow training | Check DataLoader workers, enable pin_memory |
| Poor convergence | Verify annotations, check class balance |
| Export fails | Ensure model in eval mode, check input size |
| Quantization accuracy drop | Use calibration dataset, try QAT |

### Debug Commands
```bash
# Profile training
python -m torch.profiler scripts/training/train_yolo.py ... --profile

# Check data loading speed
python -c "
from torch.utils.data import DataLoader
from ultralytics.data import YOLODataset
ds = YOLODataset('data/datasets/visdrone/train/images', imgsz=640)
loader = DataLoader(ds, batch_size=16, num_workers=8)
import time
start = time.time()
for _ in loader: pass
print(f'Time: {time.time()-start:.2f}s')
"
```

## Next Steps

After training:
1. Review [Evaluation Metrics](../evaluation/evaluation_metrics.md)
2. Run [Model Comparison](../evaluation/comparison_methodology.md)
3. Deploy with [Inference Pipeline](../inference/inference_pipeline.md)
4. Export for [Edge Deployment](../inference/model_export.md)