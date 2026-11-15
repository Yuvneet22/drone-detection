# System Architecture Documentation

## Overview

The Anti-Drone Detection System follows a modular, layered architecture designed for scalability, maintainability, and extensibility. The system integrates computer vision-based drone detection with real-time environmental monitoring and risk assessment.

## High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         ANTI-DRONE DETECTION SYSTEM                         │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐        │
│  │   PRESENTATION  │    │    APPLICATION  │    │     DOMAIN      │        │
│  │     LAYER       │◀──▶│     LAYER       │◀──▶│     LAYER       │        │
│  └─────────────────┘    └─────────────────┘    └─────────────────┘        │
│         │                       │                       │                   │
│  ┌──────▼──────┐         ┌──────▼──────┐         ┌──────▼──────┐          │
│  │  Streamlit  │         │   FastAPI   │         │  Detection  │          │
│  │  Dashboard  │         │    REST     │         │  Models     │          │
│  │  (Frontend) │         │    API      │         │  (YOLO,     │          │
│  └─────────────┘         └─────────────┘         │ Faster R-CNN,│          │
│         │                       │               │  SSD,       │          │
│  ┌──────▼──────┐         ┌──────▼──────┐         │ RetinaNet)  │          │
│  │ WebSocket   │         │  Auth &     │         └──────┬──────┘          │
│  │  Client     │         │ Rate Limit  │                │                 │
│  └─────────────┘         └─────────────┘                │                 │
│                                                         │                 │
│                    ┌────────────────────────────────────▼────────┐        │
│                    │              INFRASTRUCTURE LAYER           │        │
│                    ├─────────────────────────────────────────────┤        │
│                    │  ┌──────────┐ ┌──────────┐ ┌────────────┐  │        │
│                    │  │Database  │ │  Config  │ │  Logging   │  │        │
│                    │  │ (SQLite) │ │ Manager  │ │  Manager   │  │        │
│                    │  └──────────┘ └──────────┘ └────────────┘  │        │
│                    │  ┌──────────┐ ┌──────────┐ ┌────────────┐  │        │
│                    │  │ Hardware │ │  Sensor  │ │  Model     │  │        │
│                    │  │ Interface│ │ Manager  │ │ Registry   │  │        │
│                    │  └──────────┘ └──────────┘ └────────────┘  │        │
│                    └─────────────────────────────────────────────┘        │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Layer Descriptions

### 1. Presentation Layer
- **Streamlit Dashboard**: Interactive web UI for monitoring, configuration, and visualization
- **WebSocket Client**: Real-time updates for live detection and sensor data
- **API Documentation**: Swagger UI and ReDoc for API exploration

### 2. Application Layer
- **FastAPI REST API**: Primary interface for all system operations
- **Authentication**: API Key and JWT-based authentication
- **Rate Limiting**: Configurable request throttling
- **Request Validation**: Pydantic schema validation

### 3. Domain Layer
- **Detection Models**: Unified interface for YOLO, Faster R-CNN, SSD, RetinaNet
- **Environmental Monitoring**: Sensor data collection and processing
- **Risk Assessment**: Multi-parameter risk scoring and level classification
- **Model Comparison**: Benchmarking and evaluation framework

### 4. Infrastructure Layer
- **Database**: SQLite for persistence (detections, sensor data, risk assessments)
- **Configuration Manager**: YAML-based configuration with environment overrides
- **Logging Manager**: Structured logging with rotation
- **Hardware Interface**: GPIO, I2C abstraction for sensors
- **Sensor Manager**: Unified sensor polling and data aggregation
- **Model Registry**: Centralized model versioning and metadata

## Data Flow

### Detection Pipeline
```
Image/Video Input
       │
       ▼
┌──────────────────┐
│  Preprocessing   │ ──▶ Resize, Normalize, Augment
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Model Inference │ ──▶ YOLO/Faster R-CNN/SSD/RetinaNet
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Post-processing │ ──▶ NMS, Confidence Filtering, Format
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Result Storage  │ ──▶ Database + Optional Visualization
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  API Response    │ ──▶ JSON with Detections + Metadata
└──────────────────┘
```

### Environmental Monitoring Pipeline
```
Sensor Hardware (I2C/GPIO)
       │
       ▼
┌──────────────────┐
│  Sensor Drivers  │ ──▶ BME280, MPU6050, Anemometer
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Sensor Manager  │ ──▶ Polling, Calibration, Mock Mode
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Data Validation │ ──▶ Range checks, Outlier detection
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Risk Calculator │ ──▶ Thresholds, Weights, Scoring
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Storage & Alert │ ──▶ SQLite + WebSocket notifications
└──────────────────┘
```

## Component Interfaces

### Detection Interface (`BaseDetector`)
```python
class BaseDetector(ABC):
    @abstractmethod
    def load_model(self, weights_path: Optional[Path] = None) -> None
    
    @abstractmethod
    def predict(self, image, conf_thres, iou_thres, max_det) -> InferenceResult
    
    @abstractmethod
    def predict_batch(self, images, ...) -> List[InferenceResult]
    
    def benchmark(self, num_runs, input_size) -> Dict[str, float]
    
    def export_onnx(self, output_path, ...) -> None
```

### Sensor Interface (`BME280Base`, `MPU6050Base`, `AnemometerBase`)
```python
class SensorBase(ABC):
    @abstractmethod
    def read(self) -> Reading
    @abstractmethod
    def calibrate(self) -> bool
    @abstractmethod
    def is_available(self) -> bool
```

### Risk Calculator Interface
```python
class RiskCalculator:
    def assess(self, temperature_c, pressure_hpa, humidity_percent,
               wind_speed_ms, vibration_g) -> RiskAssessment
```

## Technology Stack

| Layer | Technology | Version |
|-------|------------|---------|
| ML Framework | PyTorch | 2.3+ |
| Detection | Ultralytics YOLO | 8.2+ |
| Detection | Torchvision | 0.18+ |
| API | FastAPI | 0.110+ |
| Frontend | Streamlit | 1.35+ |
| Database | SQLAlchemy | 2.0+ |
| Sensors | smbus2 / gpiozero | Latest |
| Visualization | Plotly | 5.20+ |
| Config | PyYAML | 6.0+ |

## Deployment Architectures

### 1. Single Machine (Development)
```
┌─────────────────────────────────────┐
│         Single Host                 │
│  ┌─────────┐  ┌─────────┐          │
│  │ FastAPI │  │Streamlit│          │
│  │ :8000   │  │ :8501   │          │
│  └────┬────┘  └────┬────┘          │
│       │            │               │
│  ┌────▼────────────▼────┐          │
│  │    SQLite DB         │          │
│  └──────────────────────┘          │
│       │            │               │
│  ┌────▼────┐  ┌────▼────┐          │
│  │ Sensors │  │  GPU    │          │
│  │ (Mock)  │  │ (CUDA)  │          │
│  └─────────┘  └─────────┘          │
└─────────────────────────────────────┘
```

### 2. Edge Deployment (Jetson)
```
┌─────────────────────────────────────┐
│         Jetson Device               │
│  ┌─────────┐  ┌─────────┐          │
│  │ FastAPI │  │Streamlit│          │
│  │ :8000   │  │ :8501   │          │
│  └────┬────┘  └────┬────┘          │
│       │            │               │
│  ┌────▼────────────▼────┐          │
│  │    SQLite DB         │          │
│  └──────────────────────┘          │
│       │            │               │
│  ┌────▼────┐  ┌────▼────┐          │
│  │ Sensors │  │ TensorRT│          │
│  │ (Real)  │  │ Optimized│          │
│  └─────────┘  └─────────┘          │
└─────────────────────────────────────┘
```

### 3. Distributed (Production)
```
┌──────────────┐   ┌──────────────┐   ┌──────────────┐
│  API Server  │   │   Workers    │   │  Dashboard   │
│  (FastAPI)   │◀─▶│  (Celery)    │   │  (Streamlit) │
└──────┬───────┘   └──────┬───────┘   └──────┬───────┘
       │                  │                  │
       ▼                  ▼                  ▼
┌──────────────────────────────────────────────────┐
│              PostgreSQL + Redis                  │
└──────────────────────────────────────────────────┘
       ▲                  ▲                  ▲
       │                  │                  │
┌──────┴──────┐   ┌──────┴──────┐   ┌──────┴──────┐
│   Sensor    │   │   Camera    │   │  Model      │
│   Nodes     │   │   Nodes     │   │  Registry   │
└─────────────┘   └─────────────┘   └─────────────┘
```

## Scalability Considerations

### Horizontal Scaling
- **API Servers**: Stateless FastAPI workers behind load balancer
- **Inference Workers**: Celery/Ray for distributed model inference
- **Model Registry**: Shared storage (S3/NFS) for model weights

### Performance Optimization
- **Model Quantization**: FP16/INT8 for edge deployment
- **TensorRT**: NVIDIA GPU optimization
- **Batch Inference**: Multi-image processing for throughput
- **Caching**: Redis for frequent API responses

### Reliability
- **Health Checks**: Kubernetes liveness/readiness probes
- **Circuit Breakers**: Hystrix-style failure isolation
- **Graceful Degradation**: Mock sensors when hardware unavailable
- **Data Retention**: Configurable TTL for sensor data

## Security

### Authentication
- API Key for service-to-service communication
- JWT for user sessions
- Role-based access control (Admin, Operator, Viewer)

### Data Protection
- HTTPS/TLS for all external communication
- Encrypted database connections
- Sensor data validation and sanitization

### Network
- API gateway for rate limiting and DDoS protection
- Internal service mesh (optional)
- Firewall rules for sensor hardware access

## Monitoring & Observability

### Metrics
- **Prometheus**: Application and system metrics
- **Grafana**: Dashboards for detection, sensor, and risk metrics
- **Custom Metrics**: Detection latency, accuracy, sensor health

### Logging
- Structured JSON logging
- Log levels: DEBUG, INFO, WARNING, ERROR, CRITICAL
- Centralized log aggregation (ELK/Loki)

### Tracing
- OpenTelemetry for distributed tracing
- Request flow tracking across services
- Performance bottleneck identification

## Future Extensibility

### Planned Enhancements
1. **Multi-Camera Support**: Camera array management and stitching
2. **Sensor Fusion**: RF, acoustic, and thermal sensor integration
3. **Tracking**: Multi-object tracking across frames (DeepSORT, ByteTrack)
4. **Countermeasures**: Jamming, net capture, laser integration
5. **Federated Learning**: Distributed model training across edge nodes
6. **Digital Twin**: Simulation environment for testing

### Plugin Architecture
- Custom detector plugins
- Custom sensor drivers
- Custom risk assessment algorithms
- Custom notification channels (Email, SMS, Slack, PagerDuty)