"""
SSD detector implementation using torchvision.
"""
from typing import List, Union, Optional, Dict, Any, Tuple
from pathlib import Path
import numpy as np
import torch
import torchvision
from torchvision.models.detection import (
    ssd300_vgg16,
    ssdlite320_mobilenet_v3_large,
    SSD300_VGG16_Weights,
    SSDLite320_MobileNet_V3_Large_Weights,
)
from torchvision.models.detection.ssd import SSDHead
from torchvision.models.detection.anchor_utils import AnchorGenerator
from PIL import Image

from src.detection.base import BaseDetector, DetectionResult, InferenceResult, ModelFactory
from src.utils.logging import get_logger


logger = get_logger(__name__)


@ModelFactory.register("ssd")
class SSDetector(BaseDetector):
    """SSD detector using torchvision."""

    def __init__(
        self,
        model_id: str,
        config: Dict[str, Any],
        device: str = "auto",
        half: bool = False
    ):
        super().__init__(model_id, config, device, half)
        self.model = None

        # Extract config
        model_config = config.get('model', {})
        self.backbone = model_config.get('backbone', 'vgg16')
        self.pretrained_backbone = model_config.get('pretrained_backbone', True)

        # SSD specific settings
        self.min_size = model_config.get('min_size', 300)
        self.max_size = model_config.get('max_size', 300)

        # Anchor generator settings
        anchor_config = model_config.get('anchor_generator', {})
        self.aspect_ratios = anchor_config.get('aspect_ratios', [[2, 3]] * 6)
        self.scales = anchor_config.get('scales', None)

        # Inference config
        inf_config = config.get('inference', {})
        self.default_conf = inf_config.get('score_thresh', 0.5)
        self.default_iou = inf_config.get('nms_thresh', 0.45)
        self.default_max_det = inf_config.get('detections_per_img', 100)

        # Loss settings
        self.box_coder_weights = model_config.get('box_coder_weights', [10.0, 10.0, 5.0, 5.0])

    def load_model(self, weights_path: Optional[Union[str, Path]] = None) -> None:
        """Load SSD model weights."""
        # Build model
        self.model = self._build_model()

        # Load custom weights if provided
        if weights_path is not None:
            weights_path = Path(weights_path)
            if weights_path.exists():
                logger.info(f"Loading SSD weights from {weights_path}")
                state_dict = torch.load(weights_path, map_location='cpu')
                self.model.load_state_dict(state_dict)
            else:
                logger.warning(f"Weights file not found: {weights_path}")

        # Move to device
        self.model.to(self._get_device())
        self.model.eval()

        logger.info(f"SSD model loaded: {self.backbone}")

    def _build_model(self) -> torch.nn.Module:
        """Build the SSD model."""
        if self.backbone == 'vgg16':
            weights = SSD300_VGG16_Weights.DEFAULT if self.pretrained_backbone else None
            model = ssd300_vgg16(weights=weights)
        elif self.backbone == 'mobilenet_v3_large':
            weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT if self.pretrained_backbone else None
            model = ssdlite320_mobilenet_v3_large(weights=weights)
        else:
            raise ValueError(f"Unsupported backbone: {self.backbone}")

        # Replace head for custom number of classes
        # Get number of anchors per location
        from torchvision.models.detection.ssd import SSD
        if isinstance(model, SSD):
            # Get anchor generator from model
            anchor_generator = model.anchor_generator
            num_anchors = anchor_generator.num_anchors_per_location()

            # Create new head
            in_channels = [512, 1024, 512, 256, 256, 256]  # VGG16 SSD defaults
            if self.backbone == 'mobilenet_v3_large':
                in_channels = [960, 1280, 512, 256, 256, 128]

            model.head = SSDHead(
                in_channels=in_channels,
                num_anchors=num_anchors,
                num_classes=self.num_classes,
            )

        # Update inference parameters
        model.score_thresh = self.default_conf
        model.nms_thresh = self.default_iou
        model.detections_per_img = self.default_max_det

        return model

    def _get_device(self) -> torch.device:
        """Get the torch device."""
        if self.device == "auto":
            if torch.cuda.is_available():
                return torch.device('cuda')
            elif torch.backends.mps.is_available():
                return torch.device('mps')
            else:
                return torch.device('cpu')
        return torch.device(self.device)

    def _prepare_image(self, image: Union[np.ndarray, Image.Image, str, Path]) -> torch.Tensor:
        """Convert input to tensor."""
        if isinstance(image, (str, Path)):
            image = Image.open(image)

        if isinstance(image, Image.Image):
            image = np.array(image)

        # Ensure RGB
        if image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)
        elif image.shape[2] == 4:
            image = image[:, :, :3]

        # Resize to model input size
        from torchvision.transforms import functional as F
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        image_tensor = F.resize(image_tensor, [self.min_size, self.max_size], antialias=True)

        # Normalize with ImageNet stats
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        image_tensor = (image_tensor - mean) / std

        return image_tensor

    def predict(
        self,
        image: Union[np.ndarray, Image.Image, str, Path],
        conf_thres: float = 0.5,
        iou_thres: float = 0.45,
        max_det: int = 100,
        **kwargs
    ) -> InferenceResult:
        """Run inference on a single image."""
        import time

        if self.model is None:
            self.load_model()

        # Prepare image
        img_tensor = self._prepare_image(image)
        if isinstance(image, (str, Path)):
            pil_img = Image.open(image)
            w, h = pil_img.size
        elif isinstance(image, Image.Image):
            w, h = image.size
        else:
            h, w = image.shape[:2]

        # Move to device
        device = self._get_device()
        img_tensor = img_tensor.to(device)

        # Run inference
        start_time = time.perf_counter()

        with torch.no_grad():
            predictions = self.model([img_tensor])

        inference_time = (time.perf_counter() - start_time) * 1000  # ms

        # Parse results
        detections = self._parse_results(predictions[0], w, h, conf_thres)

        return InferenceResult(
            detections=detections,
            inference_time_ms=inference_time,
            image_width=w,
            image_height=h,
            model_id=self.model_id,
            metadata={
                'backbone': self.backbone,
                'device': str(device),
            }
        )

    def predict_batch(
        self,
        images: List[Union[np.ndarray, Image.Image, str, Path]],
        conf_thres: float = 0.5,
        iou_thres: float = 0.45,
        max_det: int = 100,
        **kwargs
    ) -> List[InferenceResult]:
        """Run inference on a batch of images."""
        import time

        if self.model is None:
            self.load_model()

        device = self._get_device()
        img_tensors = []
        shapes = []

        for img in images:
            tensor = self._prepare_image(img)
            img_tensors.append(tensor)
            if isinstance(img, (str, Path)):
                pil_img = Image.open(img)
                shapes.append(pil_img.size)
            elif isinstance(img, Image.Image):
                shapes.append(img.size)
            else:
                h, w = img.shape[:2]
                shapes.append((w, h))

        # Stack tensors
        batch_tensor = torch.stack(img_tensors).to(device)

        # Run inference
        start_time = time.perf_counter()

        with torch.no_grad():
            predictions = self.model(batch_tensor)

        total_time = (time.perf_counter() - start_time) * 1000
        per_image_time = total_time / len(images) if images else 0

        # Parse results
        inference_results = []
        for i, (pred, (orig_w, orig_h)) in enumerate(zip(predictions, shapes)):
            detections = self._parse_results(pred, orig_w, orig_h, conf_thres)
            inference_results.append(InferenceResult(
                detections=detections,
                inference_time_ms=per_image_time,
                image_width=orig_w,
                image_height=orig_h,
                model_id=self.model_id,
                metadata={
                    'backbone': self.backbone,
                    'device': str(device),
                    'batch_size': len(images),
                }
            ))

        return inference_results

    def _parse_results(
        self,
        prediction: Dict[str, torch.Tensor],
        img_width: int,
        img_height: int,
        conf_thres: float
    ) -> List[DetectionResult]:
        """Parse model predictions into DetectionResult objects."""
        detections = []

        boxes = prediction['boxes'].cpu().numpy()
        scores = prediction['scores'].cpu().numpy()
        labels = prediction['labels'].cpu().numpy()

        # Filter by confidence
        keep = scores >= conf_thres
        boxes = boxes[keep]
        scores = scores[keep]
        labels = labels[keep]

        # Boxes are in resized image coordinates, need to scale back
        scale_x = img_width / self.max_size
        scale_y = img_height / self.min_size

        for box, score, label in zip(boxes, scores, labels):
            x_min, y_min, x_max, y_max = box

            # Scale back to original image size
            x_min *= scale_x
            y_min *= scale_y
            x_max *= scale_x
            y_max *= scale_y

            # Convert to normalized center format
            x_center = (x_min + x_max) / 2 / img_width
            y_center = (y_min + y_max) / 2 / img_height
            width = (x_max - x_min) / img_width
            height = (y_max - y_min) / img_height

            # Clamp
            x_center = np.clip(x_center, 0, 1)
            y_center = np.clip(y_center, 0, 1)
            width = np.clip(width, 0, 1)
            height = np.clip(height, 0, 1)

            # Absolute coordinates
            x_min = int(max(0, min(x_min, img_width - 1)))
            y_min = int(max(0, min(y_min, img_height - 1)))
            x_max = int(max(0, min(x_max, img_width)))
            y_max = int(max(0, min(y_max, img_height)))

            class_name = self.class_names[label] if label < len(self.class_names) else f"class_{label}"

            detections.append(DetectionResult(
                class_id=int(label),
                class_name=class_name,
                confidence=float(score),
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
        input_size: Tuple[int, int] = (300, 300),
        opset: int = 12,
        simplify: bool = True,
        dynamic: bool = False
    ) -> None:
        """Export SSD to ONNX."""
        if self.model is None:
            self.load_model()

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info(f"Exporting SSD to ONNX: {output_path}")

        dummy_input = torch.randn(1, 3, *input_size)
        device = self._get_device()
        dummy_input = dummy_input.to(device)

        torch.onnx.export(
            self.model,
            dummy_input,
            str(output_path),
            export_params=True,
            opset_version=opset,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['boxes', 'scores', 'labels'],
            dynamic_axes={
                'input': {0: 'batch_size'},
                'boxes': {0: 'batch_size'},
                'scores': {0: 'batch_size'},
                'labels': {0: 'batch_size'},
            } if dynamic else None,
        )

        if simplify:
            try:
                import onnx
                from onnxsim import simplify as onnx_simplify
                onnx_model = onnx.load(str(output_path))
                model_simp, check = onnx_simplify(onnx_model)
                if check:
                    onnx.save(model_simp, str(output_path))
                    logger.info("ONNX model simplified successfully")
            except ImportError:
                logger.warning("onnxsim not installed, skipping simplification")

        logger.info(f"ONNX export completed: {output_path}")