# Running Detection - Execution Guide

## Overview

This guide covers running drone detection in various modes: single images, video files, live camera streams, and batch processing.

## Prerequisites

- Trained model weights available
- API server running (`python run_api.py`)
- Or direct Python execution

## Detection Modes

### 1. Single Image Detection

#### Via API
```bash
# Start API server
python run_api.py

# Detect in terminal
curl -X POST "http://localhost:8000/api/v1/detect/image" \
  -F "file=@test_image.jpg" \
  -F "conf_thres=0.25" \
  -F "iou_thres=0.45" \
  -F "max_det=300"
```

#### Via Python
```python
from src.detection.yolo_detector import YOLODetector
from src.detection.base import ModelFactory
from src.utils.config import get_config

config = get_config()
model_config = config.get_model_config('yolo11n')

detector = ModelFactory.create('yolo', 'yolo11n', model_config)
detector.load_model('models/yolo/weights/best.pt')

result = detector.predict('test_image.jpg', conf_thres=0.25, iou_thres=0.45)

print(f"Detections: {len(result.detections)}")
print(f"Inference time: {result.inference_time_ms:.1f} ms")

for det in result.detections:
    print(f"  {det.class_name}: {det.confidence:.3f} at [{det.x_min}, {det.y_min}, {det.x_max}, {det.y_max}]")
```

#### Via CLI Script
```bash
# Basic usage
python scripts/inference/run_detection.py \
  --input test_image.jpg \
  --model yolo11n \
  --weights models/yolo/weights/best.pt \
  --conf 0.25

# With visualization
python scripts/inference/run_detection.py \
  --input test_image.jpg \
  --model yolo11n \
  --weights models/yolo/weights/best.pt \
  --visualize \
  --output results/
```

### 2. Video File Detection

#### Via API (Async)
```bash
# Submit video for processing
curl -X POST "http://localhost:8000/api/v1/detect/video" \
  -F "file=@test_video.mp4" \
  -F "conf_thres=0.25" \
  -F "iou_thres=0.45" \
  -F "sample_rate=1"

# Response: {"job_id": "uuid", "status": "queued"}

# Check results
curl "http://localhost:8000/api/v1/detect/results/{job_id}"
```

#### Via Python
```python
import cv2
from src.detection.yolo_detector import YOLODetector

detector = YOLODetector(...)
detector.load_model('models/yolo/weights/best.pt')

cap = cv2.VideoCapture('test_video.mp4')
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Output video writer
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('output.mp4', fourcc, fps, (width, height))

frame_count = 0
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    # Run detection every N frames
    if frame_count % 1 == 0:  # sample_rate=1
        result = detector.predict(frame, conf_thres=0.25)
        
        # Draw detections
        for det in result.detections:
            cv2.rectangle(frame, (det.x_min, det.y_min), (det.x_max, det.y_max), (0, 255, 0), 2)
            cv2.putText(frame, f"{det.class_name}: {det.confidence:.2f}", 
                       (det.x_min, det.y_min - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    out.write(frame)
    frame_count += 1

cap.release()
out.release()
```

#### Via CLI
```bash
python scripts/inference/run_detection.py \
  --input test_video.mp4 \
  --model yolo11n \
  --weights models/yolo/weights/best.pt \
  --output output_video.mp4 \
  --sample-rate 1 \
  --visualize
```

### 3. Live Camera Stream

#### Via Streamlit Dashboard
```bash
# Start dashboard
python run_streamlit.py

# Navigate to "🎯 Detection" tab
# Click "Start Live Detection"
# Select camera and model
```

#### Via Python (OpenCV)
```python
import cv2
from src.detection.yolo_detector import YOLODetector

detector = YOLODetector(...)
detector.load_model('models/yolo/weights/best.pt')

# Camera index: 0 = default, 1 = external, etc.
cap = cv2.VideoCapture(0)

# Set resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30)

print("Press 'q' to quit, 's' to save frame")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Run detection
    result = detector.predict(frame, conf_thres=0.25)
    
    # Draw results
    for det in result.detections:
        cv2.rectangle(frame, (det.x_min, det.y_min), (det.x_max, det.y_max), (0, 255, 0), 2)
        label = f"{det.class_name}: {det.confidence:.2f}"
        cv2.putText(frame, label, (det.x_min, det.y_min - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # Show FPS
    cv2.putText(frame, f"FPS: {1000/result.inference_time_ms:.1f}", 
               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    cv2.imshow('Drone Detection', frame)
    
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        cv2.imwrite(f'capture_{frame_count}.jpg', frame)

cap.release()
cv2.destroyAllWindows()
```

#### Via API WebSocket (Real-time)
```javascript
// Frontend WebSocket connection
const ws = new WebSocket('ws://localhost:8000/ws/v1/live');

ws.onmessage = (event) => {
    const data = JSON.parse(event.data);
    if (data.type === 'detection_result') {
        renderDetections(data.detections);
    }
};

// Start stream
ws.send(JSON.stringify({
    type: 'start_stream',
    camera_id: 0,
    model_id: 'yolo11n',
    conf_thres: 0.25
}));
```

### 4. Batch Processing

#### Process Directory of Images
```bash
python scripts/inference/batch_inference.py \
  --input data/test_images/ \
  --model yolo11n \
  --weights models/yolo/weights/best.pt \
  --output results/batch/ \
  --conf 0.25 \
  --save-crops \
  --save-txt
```

#### Python Batch Processing
```python
from pathlib import Path
from src.detection.yolo_detector import YOLODetector

detector = YOLODetector(...)
detector.load_model('models/yolo/weights/best.pt')

input_dir = Path('data/test_images/')
output_dir = Path('results/batch/')
output_dir.mkdir(parents=True, exist_ok=True)

image_files = list(input_dir.glob('*.jpg')) + list(input_dir.glob('*.png'))

# Process in batches
batch_size = 8
for i in range(0, len(image_files), batch_size):
    batch = image_files[i:i+batch_size]
    results = detector.predict_batch(batch, conf_thres=0.25)
    
    for img_path, result in zip(batch, results):
        # Save annotated image
        if result.detections:
            annotated = draw_detections(img_path, result.detections)
            annotated.save(output_dir / f"annotated_{img_path.name}")
        
        # Save results JSON
        import json
        with open(output_dir / f"{img_path.stem}.json", 'w') as f:
            json.dump(result.to_dict(), f, indent=2)

print(f"Processed {len(image_files)} images")
```

## Model Selection

### Available Models
```bash
# List models via API
curl http://localhost:8000/api/v1/detect/models

# Or via Python
from src.detection.base import ModelFactory
print(ModelFactory.get_available_types())
# ['yolo', 'faster_rcnn', 'ssd', 'retinanet']
```

### Switch Active Model
```bash
# Via API
curl -X POST "http://localhost:8000/api/v1/detect/models/yolo11s/select"

# Via Python
detector = get_detector('yolo11s')  # Auto-switches
```

### Model Comparison
```bash
# Quick benchmark
python scripts/inference/benchmark.py \
  --models yolo11n,yolo11s,faster_rcnn_r50,ssd_vgg16,retinanet_r50 \
  --runs 50 \
  --input-size 640,640
```

## Performance Optimization

### Inference Speed Tips

| Technique | Speedup | Trade-off |
|-----------|---------|-----------|
| FP16 (half) | ~1.5-2x | Minor accuracy drop |
| TensorRT | ~2-5x | Build time, NVIDIA only |
| INT8 Quantization | ~3-8x | Accuracy drop, calibration needed |
| Larger batch | ~1.2-2x | Higher latency per image |
| Reduce input size | ~2-4x | Accuracy drop on small objects |
| Model pruning | ~1.5-3x | Accuracy drop |

### Recommended Configurations

#### Real-time (30+ FPS)
```python
detector = ModelFactory.create('yolo', 'yolo11n', config)
detector.load_model('models/yolo/weights/yolo11n.onnx')  # TensorRT engine
# Input: 640x640, FP16, batch=1
```

#### Balanced (15-30 FPS)
```python
detector = ModelFactory.create('yolo', 'yolo11s', config)
detector.load_model('models/yolo/weights/yolo11s.pt')
# Input: 640x640, FP16, batch=1
```

#### High Accuracy (<15 FPS)
```python
detector = ModelFactory.create('yolo', 'yolo11m', config)
detector.load_model('models/yolo/weights/yolo11m.pt')
# Input: 1280x1280, FP32, batch=1
```

## Visualization

### Drawing Detections
```python
def draw_detections(image, detections, colors=None):
    """Draw bounding boxes on image."""
    import cv2
    import numpy as np
    
    if isinstance(image, (str, Path)):
        img = cv2.imread(str(image))
    elif isinstance(image, np.ndarray):
        img = image.copy()
    else:
        img = np.array(image)
    
    if colors is None:
        colors = {'drone': (0, 255, 0)}
    
    for det in detections:
        color = colors.get(det.class_name, (255, 0, 0))
        cv2.rectangle(img, (det.x_min, det.y_min), (det.x_max, det.y_max), color, 2)
        
        label = f"{det.class_name}: {det.confidence:.2f}"
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        cv2.rectangle(img, (det.x_min, det.y_min - h - 10), (det.x_min + w, det.y_min), color, -1)
        cv2.putText(img, label, (det.x_min, det.y_min - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    
    return img
```

### Save Results
```python
# Save annotated image
annotated = draw_detections('test.jpg', result.detections)
cv2.imwrite('result_annotated.jpg', annotated)

# Save detection data
import json
with open('result.json', 'w') as f:
    json.dump(result.to_dict(), f, indent=2)

# Save YOLO format labels
with open('result.txt', 'w') as f:
    for det in result.detections:
        f.write(f"{det.class_id} {det.x_center:.6f} {det.y_center:.6f} {det.width:.6f} {det.height:.6f}\n")
```

## Troubleshooting

### Common Issues

| Issue | Solution |
|-------|----------|
| No detections | Lower confidence threshold, check model weights |
| Too many false positives | Increase confidence threshold, check NMS IoU |
| Slow inference | Use smaller model, enable FP16, reduce input size |
| OOM error | Reduce batch size, use gradient checkpointing |
| Camera not found | Check camera index, permissions, drivers |

### Debug Mode
```bash
# Enable debug logging
python scripts/inference/run_detection.py \
  --input test.jpg \
  --model yolo11n \
  --debug \
  --log-level DEBUG
```

### Profile Inference
```python
import time

# Warmup
for _ in range(10):
    _ = detector.predict(frame)

# Benchmark
times = []
for _ in range(100):
    start = time.perf_counter()
    result = detector.predict(frame)
    times.append((time.perf_counter() - start) * 1000)

import numpy as np
print(f"Mean: {np.mean(times):.1f} ms")
print(f"FPS: {1000/np.mean(times):.1f}")
print(f"P95: {np.percentile(times, 95):.1f} ms")
```

## Next Steps

After detection:
1. Review [Evaluation Metrics](../evaluation/evaluation_metrics.md)
2. Run [Model Comparison](../evaluation/comparison_methodology.md)
3. Integrate with [Environmental Monitoring](../environmental/sensors.md)
4. Set up [Risk Assessment](../environmental/risk_assessment.md)