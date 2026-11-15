#!/bin/bash
# Jetson Deployment Script for Anti-Drone Detection System
# Deploy the application to Jetson device

set -e

# Configuration
PROJECT_NAME="anti-drone-detection"
REPO_URL="https://github.com/your-org/anti-drone-detection.git"
BRANCH="main"
DEPLOY_DIR="$HOME/$PROJECT_NAME"
MODELS_DIR="$DEPLOY_DIR/models"
DATA_DIR="$DEPLOY_DIR/data"
LOGS_DIR="$DEPLOY_DIR/logs"
RUNS_DIR="$DEPLOY_DIR/runs"

echo "========================================="
echo "Jetson Deployment for Anti-Drone Detection"
echo "========================================="
echo "Deploy directory: $DEPLOY_DIR"

# Parse arguments
SKIP_SETUP=false
SKIP_MODEL_DOWNLOAD=false
BUILD_ONNX=false
BUILD_TENSORRT=false
USE_DOCKER=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --skip-setup)
            SKIP_SETUP=true
            shift
            ;;
        --skip-model-download)
            SKIP_MODEL_DOWNLOAD=true
            shift
            ;;
        --build-onnx)
            BUILD_ONNX=true
            shift
            ;;
        --build-tensorrt)
            BUILD_TENSORRT=true
            shift
            ;;
        --use-docker)
            USE_DOCKER=true
            shift
            ;;
        --repo)
            REPO_URL="$2"
            shift 2
            ;;
        --branch)
            BRANCH="$2"
            shift 2
            ;;
        --dir)
            DEPLOY_DIR="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: $0 [options]"
            echo "Options:"
            echo "  --skip-setup           Skip Jetson setup"
            echo "  --skip-model-download  Skip model download"
            echo "  --build-onnx           Build ONNX models"
            echo "  --build-tensorrt       Build TensorRT engines"
            echo "  --use-docker           Deploy using Docker"
            echo "  --repo URL             Repository URL"
            echo "  --branch BRANCH        Git branch"
            echo "  --dir DIR              Deployment directory"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Run Jetson setup if not skipped
if [ "$SKIP_SETUP" = false ]; then
    echo "Running Jetson setup..."
    bash scripts/deployment/jetson_setup.sh
fi

# Create directories
mkdir -p "$MODELS_DIR"/{yolo,faster_rcnn,ssd,retinanet}/weights
mkdir -p "$DATA_DIR"/datasets
mkdir -p "$LOGS_DIR"
mkdir -p "$RUNS_DIR"

# Clone or update repository
if [ -d "$DEPLOY_DIR/.git" ]; then
    echo "Updating existing repository..."
    cd "$DEPLOY_DIR"
    git fetch origin
    git checkout "$BRANCH"
    git pull origin "$BRANCH"
else
    echo "Cloning repository..."
    git clone -b "$BRANCH" "$REPO_URL" "$DEPLOY_DIR"
    cd "$DEPLOY_DIR"
fi

# Install Python package in development mode
echo "Installing Python package..."
pip3 install --no-cache-dir -e .

# Download models if not skipped
if [ "$SKIP_MODEL_DOWNLOAD" = false ]; then
    echo "Downloading pre-trained models..."

    # YOLO models
    cd "$MODELS_DIR/yolo/weights"
    for model in yolo11n yolo11s yolo11m; do
        if [ ! -f "${model}.pt" ]; then
            echo "Downloading ${model}.pt..."
            wget -q "https://github.com/ultralytics/assets/releases/download/v8.2.0/${model}.pt" || true
        fi
    done

    # Download custom trained weights if available
    # wget -q "https://your-model-host/best_yolo11n.pt" -O best.pt || true
fi

# Build ONNX models
if [ "$BUILD_ONNX" = true ]; then
    echo "Building ONNX models..."
    cd "$DEPLOY_DIR"
    for model in yolo11n yolo11s faster_rcnn_r50 ssd_vgg16 retinanet_r50; do
        if [ -f "$MODELS_DIR/${model}/weights/best.pt" ] || [ -f "$MODELS_DIR/${model}/weights/${model}.pt" ]; then
            python scripts/inference/export_onnx.py \
                --model "$model" \
                --weights "$MODELS_DIR/${model}/weights/best.pt" \
                --format onnx \
                --half \
                --simplify \
                --output "$MODELS_DIR/${model}/weights/${model}.onnx" || true
        fi
    done
fi

# Build TensorRT engines
if [ "$BUILD_TENSORRT" = true ]; then
    echo "Building TensorRT engines..."
    cd "$DEPLOY_DIR"
    for model in yolo11n yolo11s; do
        if [ -f "$MODELS_DIR/${model}/weights/${model}.onnx" ]; then
            python scripts/inference/export_onnx.py \
                --model "$model" \
                --weights "$MODELS_DIR/${model}/weights/${model}.onnx" \
                --format engine \
                --half \
                --output "$MODELS_DIR/${model}/weights/${model}.engine" || true
        fi
    done
fi

# Deploy with Docker if requested
if [ "$USE_DOCKER" = true ]; then
    echo "Deploying with Docker..."
    cd "$DEPLOY_DIR"

    # Build image
    docker build -t anti-drone-detection:latest .

    # Stop existing containers
    docker-compose down || true

    # Start services
    docker-compose up -d --build

    echo "Docker deployment complete!"
    echo "API: http://localhost:8000"
    echo "Dashboard: http://localhost:8501"
    exit 0
fi

# Create systemd service for API
echo "Creating systemd services..."
sudo tee /etc/systemd/system/anti-drone-api.service > /dev/null <<EOF
[Unit]
Description=Anti-Drone Detection API
After=network.target

[Service]
Type=exec
User=$USER
WorkingDirectory=$DEPLOY_DIR
Environment=PYTHONPATH=$DEPLOY_DIR/src
Environment=ENVIRONMENT=production
ExecStart=$HOME/.local/bin/python run_api.py
Restart=always
RestartSec=10
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
EOF

sudo tee /etc/systemd/system/anti-drone-dashboard.service > /dev/null <<EOF
[Unit]
Description=Anti-Drone Detection Dashboard
After=network.target anti-drone-api.service

[Service]
Type=exec
User=$USER
WorkingDirectory=$DEPLOY_DIR
Environment=PYTHONPATH=$DEPLOY_DIR/src
Environment=ENVIRONMENT=production
Environment=API_BASE_URL=http://localhost:8000
ExecStart=$HOME/.local/bin/streamlit run run_streamlit.py --server.port=8501 --server.address=0.0.0.0
Restart=always
RestartSec=10
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
EOF

# Reload systemd and enable services
sudo systemctl daemon-reload
sudo systemctl enable anti-drone-api
sudo systemctl enable anti-drone-dashboard

# Start services
sudo systemctl restart anti-drone-api
sudo systemctl restart anti-drone-dashboard

# Check status
sleep 5
echo ""
echo "Service Status:"
sudo systemctl status anti-drone-api --no-pager -l
sudo systemctl status anti-drone-dashboard --no-pager -l

echo ""
echo "========================================="
echo "Deployment Complete!"
echo "========================================="
echo "API: http://$(hostname -I | awk '{print $1}'):8000"
echo "Dashboard: http://$(hostname -I | awk '{print $1}'):8501"
echo "API Docs: http://$(hostname -I | awk '{print $1}'):8000/docs"
echo ""
echo "Logs: journalctl -u anti-drone-api -f"
echo "Logs: journalctl -u anti-drone-dashboard -f"
echo ""
echo "To monitor system: jtop"
echo "========================================="