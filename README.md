# High Altitude Performance Optimisation and Robust Design of Anti-Drone System

## Overview

This project implements a comprehensive, environment-aware drone detection and identification system designed for high-altitude and challenging environmental conditions. The system combines state-of-the-art computer vision models with real-time environmental monitoring to provide robust drone detection with risk assessment capabilities.

## Features

### 🎯 Multi-Model Drone Detection
- **YOLO (Primary)**: Ultralytics YOLOv11 variants (n, s, m, l, x) for real-time detection
- **Faster R-CNN**: Two-stage detector with ResNet50/MobileNetV3 backbones for high accuracy
- **SSD**: Single-shot detector with VGG16/MobileNetV3 for balanced speed/accuracy
- **RetinaNet**: Focal loss-based detector for handling class imbalance and small objects
- **Unified Interface**: Consistent API across all models for training, inference, and evaluation

### 🌡️ Environmental Monitoring
- **BME280**: Temperature, pressure, humidity sensing via I2C
- **MPU6050**: Accelerometer/gyroscope for vibration monitoring
- **Anemometer**: Wind speed measurement via GPIO pulse counting
- **Real-time Data Collection**: Configurable polling intervals with SQLite storage
- **Mock Mode**: Full simulation support for development without hardware

### ⚠️ Risk Assessment & Safety
- **Multi-parameter Risk Scoring**: Weighted combination of environmental factors
- **Four Risk Levels**: NORMAL, MODERATE, HIGH, CRITICAL
- **Configurable Thresholds**: Per-parameter thresholds with hysteresis
- **Safety Recommendations**: Context-aware recommendations per risk level
- **Historical Analysis**: Risk trend visualization and statistics

### 📊 Model Comparison & Evaluation
- **Comprehensive Metrics**: Precision, Recall, F1-Score, mAP@0.5, mAP@0.5:0.95
- **Performance Benchmarking**: Inference time, FPS, memory usage
- **Statistical Comparison**: Side-by-side model evaluation with visualizations
- **Export Capabilities**: ONNX, TorchScript, TensorRT model export

### 🌐 Professional Web Interface
- **FastAPI Backend**: RESTful API with OpenAPI documentation
- **Streamlit Dashboard**: Interactive real-time monitoring and control
- **WebSocket Support**: Real-time updates for live detection and sensor data
- **Authentication**: API key and JWT support with rate limiting

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                      Anti-Drone System                          │
├─────────────────────────────────────────────────────────────────┤
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │   Sensing    │  │  Processing  │  │ Environmental│          │
│  │   Layer      │──▶│   Layer      │──▶│  Assessment  │          │
│  └──────────────┘  └──────────────┘  └──────────────┘          │
│       │                  │                  │                    │
│  ┌────▼────┐        ┌────▼────┐        ┌────▼────┐             │
│  │ Camera  │        │  YOLO   │        │  Risk   │             │
│  │ BME280  │        │ Faster  │        │  Score  │             │
│  │ MPU6050 │        │   R-CNN │        │ Levels  │             │
│  │Anemometer│       │   SSD   │        │Recommend│             │
│  └─────────┘        │RetinaNet│        │ations   │             │
│                     └─────────┘        └─────────┘             │
└─────────────────────────────────────────────────────────────────┘
                              │
                    ┌─────────▼─────────┐
                    │   Data Storage    │
                    │   (SQLite/CSV)    │
                    └───────────────────┘
                              │
              ┌───────────────┼───────────────┐
              ▼               ▼               ▼
        ┌──────────┐   ┌──────────┐   ┌──────────┐
        │  FastAPI │   │ Streamlit│   │  Export  │
        │  Backend │   │ Dashboard│   │  Reports │
        └──────────┘   └──────────┘   └──────────┘
```

## Quick Start

### Prerequisites
- Python 3.9+
- CUDA-capable GPU (recommended for training)
- For hardware sensors: Raspberry Pi / ESP32 with I2C/GPIO

### Installation

```bash
# Clone repository
git clone <repository-url>
cd drone_detection

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install package in development mode
pip install -e .
```

### Configuration

Copy and modify the configuration files:
```bash
cp configs/main.yaml configs/main.local.yaml
# Edit configs/main.local.yaml for your environment
```

### Running the System

#### 1. Start API Server
```bash
python run_api.py
# API available at http://localhost:8000
# Documentation at http://localhost:8000/docs
```

#### 2. Start Streamlit Dashboard
```bash
python run_streamlit.py
# Dashboard available at http://localhost:8501
```

#### 3. Run Detection (CLI)
```bash
# Image detection
python -m scripts.inference.run_detection --input image.jpg --model yolo11n

# Video detection
python -m scripts.inference.run_detection --input video.mp4 --model yolo11n

# Live camera
python -m scripts.inference.run_detection --camera 0 --model yolo11n
```

#### Live Webcam Detection
Start the API and Streamlit dashboard in separate terminals, open **Detection → Live Stream**, then click **Start Live Detection**. The default camera index is `0`; close other apps using the camera if it cannot be opened.

The default live model is `drone_yolo11s`, a single-class drone detector. Its checkpoint is from [sapoepsilon/yolov11s-drone-detector](https://huggingface.co/sapoepsilon/yolov11s-drone-detector/tree/58897d6d6fadda9dfec979fd5dd7ad9040e73365) (Apache-2.0). The model card reports evaluation on Anti-UAV-RGBT and notes lower recall for small, distant drones; validate it under your camera and lighting conditions before relying on its output.

## Project Structure

```
drone_detection/
├── configs/                 # Configuration files
│   ├── main.yaml           # Main project configuration
│   ├── model/              # Model-specific configs
│   ├── environmental/      # Sensor and risk configs
│   └── training/           # Training pipeline configs
├── data/                   # Data directories
│   ├── raw/               # Raw dataset downloads
│   ├── processed/         # Preprocessed datasets
│   ├── datasets/          # Train/val/test splits
│   └── annotations/       # Annotation files
├── models/                 # Model weights and configs
│   ├── yolo/              # YOLO models
│   ├── faster_rcnn/       # Faster R-CNN models
│   ├── ssd/               # SSD models
│   └── retinanet/         # RetinaNet models
├── src/                    # Source code
│   ├── api/               # FastAPI backend
│   ├── detection/         # Detection models
│   ├── environmental/     # Environmental monitoring
│   ├── streamlit_app/     # Streamlit frontend
│   └── utils/             # Utilities (config, logging, DB)
├── scripts/                # Executable scripts
│   ├── training/          # Training scripts
│   ├── data/              # Data processing scripts
│   ├── inference/         # Inference scripts
│   └── evaluation/        # Evaluation scripts
├── docs/                   # Documentation
├── tests/                  # Test suite
├── notebooks/              # Jupyter notebooks
├── requirements.txt        # Python dependencies
├── run_api.py             # API server entry point
└── run_streamlit.py       # Dashboard entry point
```

## Configuration

### Main Configuration (`configs/main.yaml`)

Key sections:
- **paths**: Project directory structure
- **database**: SQLite/PostgreSQL settings
- **logging**: Log levels, rotation, format
- **api**: FastAPI server configuration
- **dashboard**: Streamlit settings
- **model_registry**: Registered models with metadata
- **training/evaluation/inference**: Default parameters

### Model Configuration (`configs/model/*.yaml`)

Each model has its own config:
- **yolo.yaml**: Ultralytics YOLO hyperparameters
- **faster_rcnn.yaml**: Torchvision Faster R-CNN settings
- **ssd.yaml**: SSD configuration
- **retinanet.yaml**: RetinaNet with focal loss settings

### Environmental Configuration (`configs/environmental/sensors.yaml`)

- **sensors**: BME280, MPU6050, Anemometer settings
- **risk_thresholds**: Per-parameter risk thresholds
- **risk_weights**: Weighted risk scoring
- **risk_levels**: Level definitions and colors
- **safety_recommendations**: Per-level recommendations

## API Reference

### Detection Endpoints
- `POST /api/v1/detect/image` - Single image detection
- `POST /api/v1/detect/video` - Video file detection (async)
- `GET /api/v1/detect/results/{job_id}` - Get detection results
- `GET /api/v1/detect/models` - List available models
- `POST /api/v1/detect/models/{model_id}/select` - Switch active model
- `POST /api/v1/detect/benchmark` - Benchmark model speed

### Environmental Endpoints
- `GET /api/v1/environmental/current` - Current sensor readings
- `GET /api/v1/environmental/history` - Historical data
- `GET /api/v1/environmental/stats` - Statistical summary
- `POST /api/v1/environmental/calibrate` - Calibrate sensors

### Risk Assessment Endpoints
- `GET /api/v1/risk/current` - Current risk assessment
- `GET /api/v1/risk/history` - Risk history
- `GET /api/v1/risk/stats` - Risk statistics
- `GET /api/v1/risk/recommendations` - Safety recommendations

### Model Comparison Endpoints
- `POST /api/v1/comparison/run` - Run model comparison
- `GET /api/v1/comparison/results/{job_id}` - Get comparison results
- `GET /api/v1/comparison/history` - Comparison history
- `POST /api/v1/models/compare/benchmark` - Quick speed benchmark

### System Endpoints
- `GET /api/v1/health` - Basic health check
- `GET /api/v1/health/detailed` - Detailed component status
- `GET /api/v1/health/ready` - Kubernetes readiness probe
- `GET /api/v1/health/live` - Kubernetes liveness probe

## Training

### Prepare Dataset

```bash
# Download dataset (e.g., VisDrone, UAV-DT)
python scripts/data/download_dataset.py --dataset visdrone --output data/raw/visdrone

# Preprocess and split
python scripts/data/preprocess_dataset.py \
  --input data/raw/visdrone \
  --output data/datasets/visdrone \
  --format yolo \
  --train-split 0.7 --val-split 0.2 --test-split 0.1
```

### Train Models

```bash
# Train YOLO
python scripts/training/train_yolo.py \
  --data data/datasets/visdrone/dataset.yaml \
  --model yolo11n \
  --epochs 100 --batch-size 16 --imgsz 640

# Train Faster R-CNN
python scripts/training/train_faster_rcnn.py \
  --data data/datasets/visdrone \
  --epochs 50 --batch-size 4

# Train all models
python scripts/training/train_all.py --dataset visdrone
```

### Annotated video detection

Install FFmpeg and FFprobe on the FastAPI machine and make both available on
its PATH. The FFmpeg build needs the `fsync` filter and the `libx264` encoder.

In **Detection ? Video Detection**, upload a clip and start a job. Every source
frame stays in the annotated MP4. The sampling setting controls which frames
the detector analyzes. The source clip, job, and annotated output remain
available when switching pages within the same Streamlit session.

### Evaluate Models

```bash
# Evaluate single model
python scripts/evaluation/evaluate_model.py \
  --model yolo11n \
  --data data/datasets/visdrone/dataset.yaml \
  --split test

# Compare models
python scripts/evaluation/compare_models.py \
  --models yolo11n,yolo11s,faster_rcnn_r50,ssd_vgg16 \
  --data data/datasets/visdrone/dataset.yaml
```

## Deployment

### Docker

```bash
# Build image
docker build -t anti-drone-system .

# Run container
docker run -d \
  -p 8000:8000 \
  -p 8501:8501 \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/models:/app/models \
  anti-drone-system
```

### NVIDIA Jetson

```bash
# Run Jetson deployment script
./scripts/deployment/deploy_jetson.sh

# Or use docker-compose for Jetson
docker-compose -f docker-compose.jetson.yml up -d
```

### Systemd Service

```bash
# Install systemd services
sudo ./scripts/deployment/setup_systemd.sh

# Start services
sudo systemctl start anti-drone-api
sudo systemctl start anti-drone-dashboard
sudo systemctl enable anti-drone-api anti-drone-dashboard
```

## Hardware Setup

### Sensors Wiring

| Sensor | Interface | Pins (Raspberry Pi) |
|--------|-----------|---------------------|
| BME280 | I2C | SDA: GPIO 2, SCL: GPIO 3, VCC: 3.3V, GND: GND |
| MPU6050 | I2C | SDA: GPIO 2, SCL: GPIO 3, VCC: 3.3V, GND: GND |
| Anemometer | GPIO | Signal: GPIO 4, VCC: 3.3V, GND: GND |

### ESP32 Sensor Hub

For remote sensor deployment, use ESP32 to collect and transmit sensor data via WiFi/Serial.

See `docs/installation/sensor_wiring.md` for detailed diagrams.

## Development

### Code Style

```bash
# Format code
black src/ scripts/
isort src/ scripts/

# Lint
flake8 src/ scripts/
mypy src/
```

### Testing

```bash
# Run unit tests
pytest tests/unit -v

# Run integration tests
pytest tests/integration -v

# Run with coverage
pytest --cov=src tests/
```

### Pre-commit Hooks

```bash
# Install hooks
pre-commit install

# Run manually
pre-commit run --all-files
```

## Documentation

Comprehensive documentation is available in the `docs/` directory:

- `architecture/` - System architecture and design
- `installation/` - Installation guides for various platforms
- `dataset_setup/` - Dataset preparation and annotation guides
- `training/` - Training pipeline documentation
- `inference/` - Inference and deployment guides
- `evaluation/` - Evaluation methodology
- `execution/` - Running the system
- `api/` - API reference
- `troubleshooting/` - Common issues and solutions

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run tests and linting
5. Submit a pull request

See `CONTRIBUTING.md` for detailed guidelines.

## License

This project is licensed under the MIT License - see `LICENSE` for details.

## Citation

If you use this work in your research, please cite:

```bibtex
@article{anti_drone_system_2024,
  title={High Altitude Performance Optimisation and Robust Design of Anti-Drone System},
  author={Yuvneet and Sagar},
  journal={B.Tech Project, PIET Samalkha},
  year={2026-2027}
}
```

## Acknowledgments

- **Supervisor**: Mr. Gaurav Gulati, Assistant Professor, CSE (AI&ML)
- **Institution**: Panipat Institute of Engineering & Technology, Samalkha
- **Affiliation**: Kurukshetra University, Kurukshetra, India
- **Frameworks**: Ultralytics YOLO, PyTorch, Torchvision, FastAPI, Streamlit
- **Datasets**: VisDrone, UAV-DT, and custom high-altitude collections

## Support

For issues and questions:
- Open a GitHub issue
- Check `docs/troubleshooting/common_issues.md`
- Contact: project maintainers

---

**Project Status**: Active Development  
**Version**: 1.0.0  
**Last Updated**: 2026-11-14