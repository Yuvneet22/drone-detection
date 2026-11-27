"""
YOLO detector implementation using Ultralytics.
"""
from typing import List, Union, Optional, Dict, Any, Tuple
from pathlib import Path
import numpy as np
from PIL import Image

from src.detection.base import BaseDetector, DetectionResult, InferenceResult, ModelFactory
from src.utils.logging import get_logger


logger = get_logger(__name__)


def prediction_precision_options(half: bool) -> Dict[str, Any]:
    """Express the requested prediction precision for the installed Ultralytics."""
    from ultralytics.cfg import DEFAULT_CFG_DICT

    if "quantize" in DEFAULT_CFG_DICT:
        return {"quantize": 16 if half else None}
    return {"half": half}


@ModelFactory.register("yolo")
class YOLODetector(BaseDetector):
    """YOLO detector using Ultralytics YOLO."""

    def __init__(
        self,
        model_id: str,
        config: Dict[str, Any],
        device: str = "auto",
        half: bool = False
    ):
        super().__init__(model_id, config, device, half)
        self.model = None
        self._ultralytics_model = None

        # Extract YOLO-specific config
        self.task = config.get('model', {}).get('task', 'detect')
        self.variant = config.get('model', {}).get('variant', 'yolo11n')
        self.imgsz = config.get('inference', {}).get('imgsz', 640)

        # Default inference parameters
        self.default_conf = config.get('inference', {}).get('conf_thres', 0.25)
        self.default_iou = config.get('inference', {}).get('iou_thres', 0.45)
        self.default_max_det = config.get('inference', {}).get('max_det', 300)
        self.half = config.get('inference', {}).get('half', half)
        self.agnostic_nms = config.get('inference', {}).get('agnostic_nms', False)
        self.augment = config.get('inference', {}).get('augment', False)

    def load_model(self, weights_path: Optional[Union[str, Path]] = None) -> None:
        """Load YOLO model weights."""
        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError("Ultralytics not installed. Run: pip install ultralytics")

        if weights_path is None:
            # Use default weights from config
            weights_path = self.config.get('model', {}).get('weights', f'{self.variant}.pt')

        weights_path = Path(weights_path)

        logger.info(f"Loading YOLO model from {weights_path}")

        # Load model
        self._ultralytics_model = YOLO(str(weights_path), task=self.task)

        # Move to device
        if self.device != "auto":
            self._ultralytics_model.to(self.device)

        # Enable half precision if requested
        if self.half and self.device not in ["cpu", "mps"]:
            self._ultralytics_model.model.half()

        # Update class names from model
        if hasattr(self._ultralytics_model, 'names'):
            self.class_names = list(self._ultralytics_model.names.values())
            self.num_classes = len(self.class_names)

        logger.info(f"YOLO model loaded: {self.variant}, classes: {self.class_names}")

    def predict(
        self,
        image: Union[np.ndarray, Image.Image, str, Path],
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        max_det: int = 300,
        **kwargs
    ) -> InferenceResult:
        """Run inference on a single image."""
        import time

        if self._ultralytics_model is None:
            self.load_model()

        # Convert input to numpy array
        img_array = self._prepare_image(image)
        h, w = img_array.shape[:2]

        # Run inference
        start_time = time.perf_counter()

        results = self._ultralytics_model.predict(
            source=img_array,
            conf=conf_thres,
            iou=iou_thres,
            max_det=max_det,
            device=self.device if self.device != "auto" else None,
            agnostic_nms=self.agnostic_nms,
            augment=self.augment,
            verbose=False,
            **{**prediction_precision_options(self.half), **kwargs}
        )

        inference_time = (time.perf_counter() - start_time) * 1000  # ms

        # Parse results
        detections = self._parse_results(results[0], w, h)

        return InferenceResult(
            detections=detections,
            inference_time_ms=inference_time,
            image_width=w,
            image_height=h,
            model_id=self.model_id,
            metadata={
                'variant': self.variant,
                'device': str(self.device),
                'half': self.half,
            }
        )

    def predict_batch(
        self,
        images: List[Union[np.ndarray, Image.Image, str, Path]],
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        max_det: int = 300,
        **kwargs
    ) -> List[InferenceResult]:
        """Run inference on a batch of images."""
        import time

        if self._ultralytics_model is None:
            self.load_model()

        # Prepare all images
        img_arrays = [self._prepare_image(img) for img in images]
        shapes = [(img.shape[1], img.shape[0]) for img in img_arrays]  # (w, h)

        # Run batch inference
        start_time = time.perf_counter()

        results = self._ultralytics_model.predict(
            source=img_arrays,
            conf=conf_thres,
            iou=iou_thres,
            max_det=max_det,
            device=self.device if self.device != "auto" else None,
            agnostic_nms=self.agnostic_nms,
            augment=self.augment,
            verbose=False,
            **{**prediction_precision_options(self.half), **kwargs}
        )

        total_time = (time.perf_counter() - start_time) * 1000  # ms
        per_image_time = total_time / len(images) if images else 0

        # Parse results for each image
        inference_results = []
        for i, (result, (w, h)) in enumerate(zip(results, shapes)):
            detections = self._parse_results(result, w, h)
            inference_results.append(InferenceResult(
                detections=detections,
                inference_time_ms=per_image_time,
                image_width=w,
                image_height=h,
                model_id=self.model_id,
                metadata={
                    'variant': self.variant,
                    'device': str(self.device),
                    'half': self.half,
                    'batch_size': len(images),
                }
            ))

        return inference_results

    def _prepare_image(self, image: Union[np.ndarray, Image.Image, str, Path]) -> np.ndarray:
        """Convert input to numpy array."""
        if isinstance(image, (str, Path)):
            image = Image.open(image)

        if isinstance(image, Image.Image):
            image = np.array(image)

        # Ensure RGB
        if image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)
        elif image.shape[2] == 4:
            image = image[:, :, :3]

        return image

    def _parse_results(self, result, img_width: int, img_height: int) -> List[DetectionResult]:
        """Parse Ultralytics results into DetectionResult objects."""
        detections = []

        if result.boxes is None or len(result.boxes) == 0:
            return detections

        boxes = result.boxes.xywhn.cpu().numpy()  # normalized xywh
        confidences = result.boxes.conf.cpu().numpy()
        class_ids = result.boxes.cls.cpu().numpy().astype(int)

        for i, (box, conf, cls_id) in enumerate(zip(boxes, confidences, class_ids)):
            x_center, y_center, width, height = box

            # Clamp to [0, 1]
            x_center = np.clip(x_center, 0, 1)
            y_center = np.clip(y_center, 0, 1)
            width = np.clip(width, 0, 1)
            height = np.clip(height, 0, 1)

            # Absolute coordinates
            x_min = int((x_center - width / 2) * img_width)
            y_min = int((y_center - height / 2) * img_height)
            x_max = int((x_center + width / 2) * img_width)
            y_max = int((y_center + height / 2) * img_height)

            # Clamp to image bounds
            x_min = max(0, min(x_min, img_width - 1))
            y_min = max(0, min(y_min, img_height - 1))
            x_max = max(0, min(x_max, img_width))
            y_max = max(0, min(y_max, img_height))

            class_name = self.class_names[cls_id] if cls_id < len(self.class_names) else f"class_{cls_id}"

            detections.append(DetectionResult(
                class_id=int(cls_id),
                class_name=class_name,
                confidence=float(conf),
                x_center=float(x_center),
                y_center=float(y_center),
                width=float(width),
                height=float(height),
                x_min=x_min,
                y_min=y_min,
                x_max=x_max,
                y_max=y_max,
            ))

        return detections

    def export_onnx(
        self,
        output_path: Union[str, Path],
        input_size: Tuple[int, int] = (640, 640),
        opset: int = 12,
        simplify: bool = True,
        dynamic: bool = False
    ) -> None:
        """Export YOLO model to ONNX format."""
        if self._ultralytics_model is None:
            self.load_model()

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info(f"Exporting YOLO model to ONNX: {output_path}")

        self._ultralytics_model.export(
            format='onnx',
            imgsz=input_size,
            opset=opset,
            simplify=simplify,
            dynamic=dynamic,
            half=self.half,
            device=self.device if self.device != "auto" else 'cpu',
        )

        # Move exported file to desired location if needed
        exported_path = Path(f"{self.variant}.onnx")
        if exported_path.exists() and exported_path != output_path:
            exported_path.rename(output_path)

        logger.info(f"ONNX export completed: {output_path}")

    def train(
        self,
        data_yaml: Union[str, Path],
        epochs: int = 100,
        batch_size: int = 16,
        imgsz: int = 640,
        **kwargs
    ) -> Dict[str, Any]:
        """Train the YOLO model."""
        if self._ultralytics_model is None:
            self.load_model()

        train_config = self.config.get('training', {})

        # Merge configs
        train_args = {
            'data': str(data_yaml),
            'epochs': epochs,
            'batch': batch_size,
            'imgsz': imgsz,
            'device': self.device if self.device != "auto" else None,
            'half': self.half,
            'verbose': True,
            **train_config,
            **kwargs,
        }

        logger.info(f"Starting YOLO training with args: {train_args}")

        results = self._ultralytics_model.train(**train_args)

        return {
            'best_mAP50': float(results.results_dict['metrics/mAP50(B)']),
            'best_mAP50_95': float(results.results_dict['metrics/mAP50-95(B)']),
            'best_epoch': int(results.best_epoch) if hasattr(results, 'best_epoch') else -1,
            'weights_path': str(results.save_dir / 'weights' / 'best.pt'),
        }

    def validate(
        self,
        data_yaml: Union[str, Path],
        **kwargs
    ) -> Dict[str, Any]:
        """Validate the YOLO model."""
        if self._ultralytics_model is None:
            self.load_model()

        val_config = self.config.get('validation', {})

        val_args = {
            'data': str(data_yaml),
            'device': self.device if self.device != "auto" else None,
            'half': self.half,
            **val_config,
            **kwargs,
        }

        results = self._ultralytics_model.val(**val_args)

        return {
            'mAP50': float(results.results_dict['metrics/mAP50(B)']),
            'mAP50_95': float(results.results_dict['metrics/mAP50-95(B)']),
            'precision': float(results.results_dict['metrics/precision(B)']),
            'recall': float(results.results_dict['metrics/recall(B)']),
        }