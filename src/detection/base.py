"""
Base classes for object detection models.
Defines the common interface that all detection models must implement.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Tuple, Union
from pathlib import Path
import time
import numpy as np
from PIL import Image


@dataclass
class DetectionResult:
    """Single detection result."""
    class_id: int
    class_name: str
    confidence: float
    # Normalized coordinates (0-1)
    x_center: float
    y_center: float
    width: float
    height: float
    # Absolute coordinates (pixels)
    x_min: int = 0
    y_min: int = 0
    x_max: int = 0
    y_max: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            'class_id': self.class_id,
            'class_name': self.class_name,
            'confidence': self.confidence,
            'bbox_normalized': [self.x_center, self.y_center, self.width, self.height],
            'bbox_absolute': [self.x_min, self.y_min, self.x_max, self.y_max],
        }

    @property
    def bbox_xyxy_normalized(self) -> Tuple[float, float, float, float]:
        """Return bounding box as (x1, y1, x2, y2) normalized."""
        x1 = self.x_center - self.width / 2
        y1 = self.y_center - self.height / 2
        x2 = self.x_center + self.width / 2
        y2 = self.y_center + self.height / 2
        return (x1, y1, x2, y2)

    @property
    def bbox_xyxy_absolute(self, image_width: int, image_height: int) -> Tuple[int, int, int, int]:
        """Return bounding box as (x1, y1, x2, y2) in absolute pixels."""
        x1 = int((self.x_center - self.width / 2) * image_width)
        y1 = int((self.y_center - self.height / 2) * image_height)
        x2 = int((self.x_center + self.width / 2) * image_width)
        y2 = int((self.y_center + self.height / 2) * image_height)
        return (x1, y1, x2, y2)


@dataclass
class InferenceResult:
    """Complete inference result for an image/frame."""
    detections: List[DetectionResult]
    inference_time_ms: float
    image_width: int
    image_height: int
    model_id: str
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            'detections': [d.to_dict() for d in self.detections],
            'inference_time_ms': self.inference_time_ms,
            'image_size': [self.image_width, self.image_height],
            'model_id': self.model_id,
            'timestamp': self.timestamp,
            'num_detections': len(self.detections),
            'metadata': self.metadata,
        }

    def filter_by_confidence(self, threshold: float) -> 'InferenceResult':
        """Return new result with only detections above confidence threshold."""
        filtered = [d for d in self.detections if d.confidence >= threshold]
        return InferenceResult(
            detections=filtered,
            inference_time_ms=self.inference_time_ms,
            image_width=self.image_width,
            image_height=self.image_height,
            model_id=self.model_id,
            timestamp=self.timestamp,
            metadata=self.metadata.copy()
        )

    def get_max_confidence(self) -> float:
        """Get maximum confidence among detections."""
        if not self.detections:
            return 0.0
        return max(d.confidence for d in self.detections)

    def get_avg_confidence(self) -> float:
        """Get average confidence among detections."""
        if not self.detections:
            return 0.0
        return sum(d.confidence for d in self.detections) / len(self.detections)


class BaseDetector(ABC):
    """Abstract base class for all object detectors."""

    def __init__(
        self,
        model_id: str,
        config: Dict[str, Any],
        device: str = "auto",
        half: bool = False
    ):
        self.model_id = model_id
        self.config = config
        self.device = device
        self.half = half
        self.model = None
        self.class_names: List[str] = config.get('class_names', ['drone'])
        self.num_classes = len(self.class_names)
        self._warmup_done = False
        self._inference_times: List[float] = []

    @abstractmethod
    def load_model(self, weights_path: Optional[Union[str, Path]] = None) -> None:
        """Load the model weights."""
        pass

    @abstractmethod
    def predict(
        self,
        image: Union[np.ndarray, Image.Image, str, Path],
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        max_det: int = 300,
        **kwargs
    ) -> InferenceResult:
        """Run inference on an image."""
        pass

    @abstractmethod
    def predict_batch(
        self,
        images: List[Union[np.ndarray, Image.Image, str, Path]],
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        max_det: int = 300,
        **kwargs
    ) -> List[InferenceResult]:
        """Run inference on a batch of images."""
        pass

    def warmup(self, num_runs: int = 5, input_size: Tuple[int, int] = (640, 640)) -> None:
        """Warm up the model with dummy inputs."""
        if self._warmup_done:
            return

        dummy_image = np.random.randint(0, 255, (*input_size[::-1], 3), dtype=np.uint8)

        for _ in range(num_runs):
            _ = self.predict(dummy_image, conf_thres=0.25, iou_thres=0.45)

        self._warmup_done = True
        self._inference_times.clear()

    def benchmark(
        self,
        num_runs: int = 100,
        input_size: Tuple[int, int] = (640, 640),
        conf_thres: float = 0.25,
        iou_thres: float = 0.45
    ) -> Dict[str, float]:
        """Benchmark inference speed."""
        self.warmup(num_runs=5, input_size=input_size)

        dummy_image = np.random.randint(0, 255, (*input_size[::-1], 3), dtype=np.uint8)
        times = []

        for _ in range(num_runs):
            start = time.perf_counter()
            _ = self.predict(dummy_image, conf_thres=conf_thres, iou_thres=iou_thres)
            elapsed = (time.perf_counter() - start) * 1000  # ms
            times.append(elapsed)

        times = np.array(times)
        return {
            'mean_ms': float(times.mean()),
            'std_ms': float(times.std()),
            'min_ms': float(times.min()),
            'max_ms': float(times.max()),
            'median_ms': float(np.median(times)),
            'fps': 1000.0 / times.mean(),
            'p95_ms': float(np.percentile(times, 95)),
            'p99_ms': float(np.percentile(times, 99)),
        }

    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        return {
            'model_id': self.model_id,
            'model_type': self.__class__.__name__,
            'device': str(self.device),
            'half_precision': self.half,
            'num_classes': self.num_classes,
            'class_names': self.class_names,
            'warmup_done': self._warmup_done,
        }

    def export_onnx(
        self,
        output_path: Union[str, Path],
        input_size: Tuple[int, int] = (640, 640),
        opset: int = 12,
        simplify: bool = True,
        dynamic: bool = False
    ) -> None:
        """Export model to ONNX format. Override in subclasses."""
        raise NotImplementedError("ONNX export not implemented for this model type")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.cleanup()

    def cleanup(self) -> None:
        """Clean up resources."""
        if self.model is not None:
            del self.model
            self.model = None
        # Clear GPU cache if using CUDA
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


class ModelFactory:
    """Factory for creating detector instances."""

    _registry: Dict[str, type] = {}

    @classmethod
    def register(cls, model_type: str):
        """Decorator to register a detector class."""
        def wrapper(detector_class: type):
            cls._registry[model_type.lower()] = detector_class
            return detector_class
        return wrapper

    @classmethod
    def create(
        cls,
        model_type: str,
        model_id: str,
        config: Dict[str, Any],
        device: str = "auto",
        half: bool = False
    ) -> BaseDetector:
        """Create a detector instance."""
        model_type = model_type.lower()
        if model_type not in cls._registry:
            raise ValueError(
                f"Unknown model type: {model_type}. "
                f"Available: {list(cls._registry.keys())}"
            )

        detector_class = cls._registry[model_type]
        return detector_class(model_id, config, device, half)

    @classmethod
    def get_available_types(cls) -> List[str]:
        """Get list of available model types."""
        return list(cls._registry.keys())