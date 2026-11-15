#!/bin/bash
# Jetson Setup Script for Anti-Drone Detection System
# Run on Jetson device to prepare environment

set -e

echo "========================================="
echo "Jetson Setup for Anti-Drone Detection"
echo "========================================="

# Detect Jetson model
JETSON_MODEL=$(cat /proc/device-tree/model 2>/dev/null | tr -d '\0' || echo "Unknown")
echo "Detected: $JETSON_MODEL"

# Update system
echo "Updating system packages..."
sudo apt-get update
sudo apt-get upgrade -y

# Install system dependencies
echo "Installing system dependencies..."
sudo apt-get install -y \
    python3-pip \
    python3-dev \
    python3-venv \
    build-essential \
    cmake \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    libopenblas-dev \
    libomp-dev \
    v4l2loopback-dkms \
    v4l2loopback-utils \
    jetson-stats \
    nvidia-jetpack

# Install Python dependencies
echo "Upgrading pip..."
pip3 install --upgrade pip setuptools wheel

# Install PyTorch for Jetson (use NVIDIA's pre-built wheels)
echo "Installing PyTorch for Jetson..."
# Check JetPack version
JP_VERSION=$(dpkg -l | grep nvidia-jetpack | awk '{print $3}' | cut -d'.' -f1,2)
echo "JetPack version: $JP_VERSION"

if [[ "$JP_VERSION" == "5.1" ]] || [[ "$JP_VERSION" == "5.1.1" ]] || [[ "$JP_VERSION" == "5.1.2" ]]; then
    # JetPack 5.1.x - PyTorch 2.0
    pip3 install --no-cache-dir torch==2.0.0 torchvision==0.15.1 --index-url https://download.pytorch.org/whl/cu118
elif [[ "$JP_VERSION" == "6.0" ]] || [[ "$JP_VERSION" == "6.1" ]]; then
    # JetPack 6.x - PyTorch 2.3+
    pip3 install --no-cache-dir torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cu121
else
    # Default to latest compatible
    pip3 install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu118
fi

# Install TensorRT Python bindings (usually pre-installed on Jetson)
echo "Checking TensorRT..."
python3 -c "import tensorrt; print(f'TensorRT version: {tensorrt.__version__}')" 2>/dev/null || \
    echo "TensorRT not found in Python, using system installation"

# Install ONNX Runtime for Jetson
echo "Installing ONNX Runtime..."
pip3 install --no-cache-dir onnxruntime-gpu==1.18.0

# Install other dependencies
echo "Installing project dependencies..."
pip3 install --no-cache-dir \
    ultralytics==8.2.0 \
    opencv-python==4.9.0 \
    numpy==1.26.0 \
    pandas==2.2.0 \
    matplotlib==3.8.0 \
    seaborn==0.13.0 \
    Pillow==10.0.0 \
    albumentations==1.4.0 \
    fastapi==0.110.0 \
    uvicorn==0.29.0 \
    pydantic==2.7.0 \
    pydantic-settings==2.3.0 \
    python-multipart==0.0.9 \
    streamlit==1.35.0 \
    plotly==5.20.0 \
    sqlalchemy==2.0.0 \
    alembic==1.13.0 \
    pyyaml==6.0.1 \
    tqdm==4.66.0 \
    requests==2.31.0 \
    psutil==5.9.0 \
    python-dotenv==1.0.0 \
    onnx==1.16.0 \
    onnxsim==0.4.0 \
    scikit-learn==1.4.0 \
    scipy==1.13.0 \
    pycocotools

# Install Jetson-specific packages
echo "Installing Jetson utilities..."
pip3 install --no-cache-dir jetson-stats jtop

# Configure swap for memory-intensive operations
echo "Configuring swap..."
sudo /usr/bin/jetson_clocks --show 2>/dev/null || true

# Create swap file if not exists (8GB)
if [ ! -f /swapfile ]; then
    echo "Creating 8GB swap file..."
    sudo fallocate -l 8G /swapfile
    sudo chmod 600 /swapfile
    sudo mkswap /swapfile
    sudo swapon /swapfile
    echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
fi

# Set up USB camera permissions
echo "Setting up camera permissions..."
sudo usermod -a -G video $USER
sudo usermod -a -G dialout $USER

# Create udev rule for cameras
sudo tee /etc/udev/rules.d/99-camera.rules > /dev/null <<EOF
# USB Camera permissions
SUBSYSTEM=="video4linux", GROUP="video", MODE="0666"
SUBSYSTEM=="usb", ATTR{idVendor}=="*", ATTR{idProduct}=="*", GROUP="video", MODE="0666"
EOF

sudo udevadm control --reload-rules
sudo udevadm trigger

# Optimize for performance
echo "Applying performance optimizations..."
# Disable desktop effects if running headless
if [ -z "$DISPLAY" ]; then
    echo "Running headless - desktop optimizations skipped"
fi

# Set CPU governor to performance
echo "Setting CPU governor to performance..."
for cpu in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
    echo performance | sudo tee $cpu > /dev/null 2>&1 || true
done

# Set GPU to max frequency
echo "Setting GPU to max frequency..."
sudo /usr/bin/jetson_clocks 2>/dev/null || true

# Create project directory
PROJECT_DIR="$HOME/anti-drone-detection"
mkdir -p $PROJECT_DIR/{models,data,logs,runs}

echo "========================================="
echo "Jetson Setup Complete!"
echo "========================================="
echo "Project directory: $PROJECT_DIR"
echo ""
echo "Next steps:"
echo "1. Clone the repository to $PROJECT_DIR"
echo "2. Run: pip install -e ."
echo "3. Download models to $PROJECT_DIR/models/"
echo "4. Run: python run_api.py"
echo ""
echo "To monitor system: jtop"
echo "To check GPU: sudo /usr/bin/jetson_clocks --show"
echo "========================================="