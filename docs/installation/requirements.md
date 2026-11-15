# Installation Requirements

## System Requirements

### Minimum Hardware
| Component | Minimum | Recommended |
|-----------|---------|-------------|
| CPU | 4 cores, 2.5 GHz | 8+ cores, 3.5 GHz |
| RAM | 8 GB | 16+ GB |
| GPU | NVIDIA GTX 1060 6GB | NVIDIA RTX 3080 10GB+ |
| Storage | 20 GB SSD | 50+ GB NVMe SSD |
| OS | Ubuntu 20.04+ / Windows 10+ | Ubuntu 22.04 LTS |

### For Edge Deployment (Jetson)
| Component | Jetson Nano | Jetson Orin Nano | Jetson Orin AGX |
|-----------|-------------|------------------|-----------------|
| GPU | 128-core Maxwell | 1024-core Ampere | 2048-core Ampere |
| RAM | 4 GB LPDDR4 | 8 GB LPDDR5 | 32/64 GB LPDDR5 |
| Storage | 16 GB eMMC | NVMe SSD | NVMe SSD |
| JetPack | 4.6+ | 5.1+ | 5.1+ |

### Sensor Hardware
| Sensor | Interface | Voltage | Library |
|--------|-----------|---------|---------|
| BME280 | I2C (0x76/0x77) | 3.3V | Adafruit CircuitPython / smbus2 |
| MPU6050 | I2C (0x68) | 3.3V | Adafruit CircuitPython / smbus2 |
| Anemometer | GPIO (pulse) | 3.3V/5V | RPi.GPIO / gpiozero |
| Camera | USB / CSI | 5V | OpenCV / V4L2 |

## Software Dependencies

### Python Environment
```bash
Python >= 3.9, < 3.13
pip >= 23.0
setuptools >= 68.0
wheel >= 0.40
```

### Core ML/DL Libraries
```txt
torch>=2.3.0
torchvision>=0.18.0
ultralytics>=8.2.0
opencv-python>=4.9.0
```

### Data Processing
```txt
numpy>=1.26.0
pandas>=2.2.0
matplotlib>=3.8.0
seaborn>=0.13.0
Pillow>=10.0.0
albumentations>=1.4.0
```

### Backend API
```txt
fastapi>=0.110.0
uvicorn>=0.29.0
pydantic>=2.7.0
pydantic-settings>=2.3.0
python-multipart>=0.0.9
```

### Frontend Dashboard
```txt
streamlit>=1.35.0
plotly>=5.20.0
```

### Database
```txt
sqlalchemy>=2.0.0
alembic>=1.13.0
```

### Utilities
```txt
pyyaml>=6.0.1
tqdm>=4.66.0
requests>=2.31.0
psutil>=5.9.0
python-dotenv>=1.0.0
```

### Model Export
```txt
onnx>=1.16.0
onnxruntime>=1.18.0
```

### Evaluation
```txt
scikit-learn>=1.4.0
scipy>=1.13.0
```

### Development Tools
```txt
pytest>=8.2.0
black>=24.3.0
isort>=5.13.0
flake8>=7.0.0
mypy>=1.10.0
pre-commit>=3.7.0
```

### Optional: Hardware Interface
```txt
# For Raspberry Pi / Jetson GPIO
# RPi.GPIO>=0.7.1
# gpiozero>=2.0.0

# For I2C sensors
# adafruit-circuitpython-bme280>=5.1
# adafruit-circuitpython-mpu6050>=1.1
# adafruit-blinka>=8.0
```

## Installation Methods

### Method 1: pip (Recommended)
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/macOS
# venv\Scripts\activate  # Windows

# Upgrade pip
pip install --upgrade pip

# Install from requirements
pip install -r requirements.txt

# Install package in development mode
pip install -e .
```

### Method 2: Conda (For CUDA Management)
```bash
# Create conda environment
conda create -n anti-drone python=3.10
conda activate anti-drone

# Install PyTorch with CUDA (adjust for your CUDA version)
conda install pytorch torchvision pytorch-cuda=11.8 -c pytorch -c nvidia

# Install other dependencies
pip install -r requirements.txt
pip install -e .
```

### Method 3: Docker
```bash
# Build image
docker build -t anti-drone-system .

# Run container
docker run -d \
  --name anti-drone \
  -p 8000:8000 \
  -p 8501:8501 \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/configs:/app/configs \
  --gpus all \
  anti-drone-system
```

### Method 4: Jetson (Native)
```bash
# On Jetson device
git clone <repository>
cd drone_detection

# Install system dependencies
sudo apt-get update
sudo apt-get install -y \
  python3-pip python3-venv \
  libopenblas-dev libomp-dev \
  i2c-tools gpiod

# Enable I2C
sudo usermod -a -G i2c,gpio $USER
# Reboot required

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install PyTorch for Jetson (JetPack 5.x)
pip install --no-cache-dir \
  --index-url https://download.pytorch.org/whl/cu118 \
  torch torchvision

# Install other dependencies
pip install -r requirements.txt
pip install -e .

# Install Jetson-specific packages
pip install jetson-stats
```

## CUDA Installation

### Ubuntu 22.04
```bash
# Install NVIDIA driver
sudo apt update
sudo apt install -y nvidia-driver-535

# Install CUDA Toolkit
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-ubuntu2204.pin
sudo mv cuda-ubuntu2204.pin /etc/apt/preferences.d/cuda-repository-pin-600
wget https://developer.download.nvidia.com/compute/cuda/12.2.0/local_installers/cuda-repo-ubuntu2204-12-2-local_12.2.0-535.54.03-1_amd64.deb
sudo dpkg -i cuda-repo-ubuntu2204-12-2-local_12.2.0-535.54.03-1_amd64.deb
sudo cp /var/cuda-repo-ubuntu2204-12-2-local/cuda-*-keyring.gpg /usr/share/keyrings/
sudo apt update
sudo apt install -y cuda-toolkit-12-2

# Add to PATH
echo 'export PATH=/usr/local/cuda-12.2/bin:$PATH' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=/usr/local/cuda-12.2/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
source ~/.bashrc
```

### Verify CUDA
```bash
nvcc --version
nvidia-smi
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"
```

## Sensor Setup

### Raspberry Pi I2C
```bash
# Enable I2C
sudo raspi-config nonint do_i2c 0

# Install I2C tools
sudo apt-get install -y i2c-tools

# Detect sensors
sudo i2cdetect -y 1
# Should show 0x68 (MPU6050) and 0x76/0x77 (BME280)
```

### Raspberry Pi GPIO
```bash
# Install GPIO libraries
sudo apt-get install -y python3-rpi.gpio python3-gpiozero

# Test GPIO
python3 -c "import RPi.GPIO as GPIO; print('GPIO OK')"
```

### ESP32 Sensor Hub (Alternative)
For remote sensor deployment, use ESP32 with:
- BME280 on I2C (GPIO 21/22)
- MPU6050 on I2C (GPIO 21/22)
- Anemometer on GPIO (pulse counting)
- WiFi/Serial communication to main system

## Verification

### Test Installation
```bash
# Test Python imports
python -c "
import torch
import torchvision
import ultralytics
import cv2
import fastapi
import streamlit
import sqlalchemy
print('All imports successful!')
print(f'PyTorch: {torch.__version__}')
print(f'CUDA: {torch.cuda.is_available()}')
print(f'YOLO: {ultralytics.__version__}')
"

# Test configuration
python -c "
from src.utils.config import get_config
config = get_config()
print('Config loaded:', config.get('project.name'))
"

# Test database
python -c "
from src.utils.database import init_database
init_database()
print('Database initialized')
"

# Test API
python run_api.py &
sleep 5
curl http://localhost:8000/api/v1/health
kill %1

# Test Streamlit
streamlit run src/streamlit_app/main.py --server.headless true &
sleep 10
curl http://localhost:8501/_stcore/health
kill %1
```

### Test Sensors (Mock Mode)
```bash
# Test sensor manager
python -c "
from src.environmental.sensors.sensor_manager import SensorManager
sm = SensorManager(mock=True)
data = sm.read_all()
print('Temperature:', data.bme280.temperature_c if data.bme280 else 'N/A')
print('Vibration:', data.mpu6050.vibration_magnitude if data.mpu6050 else 'N/A')
print('Wind:', data.anemometer.wind_speed_ms if data.anemometer else 'N/A')
"
```

### Test Detection
```bash
# Download test image
wget -O test.jpg "https://ultralytics.com/images/bus.jpg"

# Run detection
python -c "
from src.detection.yolo_detector import YOLODetector
from src.detection.base import ModelFactory
from src.utils.config import get_config

config = get_config()
model_config = config.get_model_config('yolo11n')
detector = ModelFactory.create('yolo', 'yolo11n', model_config)
detector.load_model()  # Uses pretrained COCO weights
result = detector.predict('test.jpg')
print(f'Detections: {len(result.detections)}')
for d in result.detections:
    print(f'  {d.class_name}: {d.confidence:.2f}')
"
```

## Troubleshooting Installation

### Common Issues

| Issue | Solution |
|-------|----------|
| `torch.cuda.is_available()` returns False | Reinstall PyTorch with correct CUDA version |
| `ModuleNotFoundError: ultralytics` | `pip install ultralytics` |
| `ImportError: libGL.so.1` | `sudo apt-get install libgl1-mesa-glx` |
| `Permission denied: /dev/i2c-1` | Add user to i2c group: `sudo usermod -a -G i2c $USER` |
| `streamlit: command not found` | `pip install streamlit` |
| Database locked | Ensure no other process using SQLite file |

### Platform-Specific Notes

#### Windows
- Use `python` instead of `python3`
- Virtual environment: `venv\Scripts\activate`
- Some sensor libraries not available (use mock mode)
- GPU: Ensure CUDA Toolkit and cuDNN installed

#### macOS (Apple Silicon)
- Use `conda` for PyTorch (MPS support)
- `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`
- Sensors: Use mock mode or USB-I2C adapter

#### Jetson
- Use JetPack SDK Manager for OS installation
- PyTorch: Use NVIDIA's pre-built wheels for JetPack version
- TensorRT: Included in JetPack, use for optimization

## Next Steps

After successful installation:
1. Review [Dataset Setup Guide](../dataset_setup/dataset_requirements.md)
2. Configure [Sensor Wiring](../installation/sensor_wiring.md)
3. Run [Training Pipeline](../training/training_pipeline.md)
4. Start [API Server](../execution/run_api.md) and [Dashboard](../execution/run_streamlit.md)