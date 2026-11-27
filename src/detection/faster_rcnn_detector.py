"""
Faster R-CNN detector implementation using torchvision.
"""
from typing import List, Union, Optional, Dict, Any, Tuple
from pathlib import Path
import numpy as np
import torch
import torchvision
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn_v2,
    fasterrcnn_resnet50_fpn,
    fasterrcnn_mobilenet_v3_large_fpn,
    FasterRCNN_ResNet50_FPN_V2_Weights,
    FasterRCNN_ResNet50_FPN_Weights,
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from PIL import Image

from src.detection.base import BaseDetector, DetectionResult, InferenceResult, ModelFactory
from src.utils.logging import get_logger


logger = get_logger(__name__)


@ModelFactory.register("faster_rcnn")
class FasterRCNNDetector(BaseDetector):
    """Faster R-CNN detector using torchvision."""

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
        self.backbone = model_config.get('backbone', 'resnet50')
        self.pretrained_backbone = model_config.get('pretrained_backbone', True)

        # Inference config
        inf_config = config.get('inference', {})
        self.default_conf = inf_config.get('score_thresh', 0.5)
        self.default_iou = inf_config.get('nms_thresh', 0.5)
        self.default_max_det = inf_config.get('detections_per_img', 100)

        # RPN config
        rpn_config = model_config.get('rpn_anchor_generator', {})
        self.rpn_sizes = rpn_config.get('sizes', [[32], [64], [128], [256], [512]])
        self.rpn_aspect_ratios = rpn_config.get('aspect_ratios', [[0.5, 1.0, 2.0]])

        # Box head config
        box_config = model_config
        self.box_score_thresh = box_config.get('box_score_thresh', 0.05)
        self.box_nms_thresh = box_config.get('box_nms_thresh', 0.5)
        self.box_detections_per_img = box_config.get('box_detections_per_img', 100)

    def load_model(self, weights_path: Optional[Union[str, Path]] = None) -> None:
        """Load Faster R-CNN model weights."""
        # Build model
        self.model = self._build_model()

        # Load custom weights if provided
        if weights_path is not None:
            weights_path = Path(weights_path)
            if weights_path.exists():
                logger.info(f"Loading Faster R-CNN weights from {weights_path}")
                state_dict = torch.load(weights_path, map_location='cpu')
                self.model.load_state_dict(state_dict)
            else:
                logger.warning(f"Weights file not found: {weights_path}")

        # Move to device
        self.model.to(self._get_device())
        self.model.eval()

        # Half precision not typically used for Faster R-CNN
        if self.half and self._get_device().type == 'cuda':
            self.model.half()

        logger.info(f"Faster R-CNN model loaded: {self.backbone}")

    def _build_model(self) -> torch.nn.Module:
        """Build the Faster R-CNN model."""
        # Select backbone and weights
        if self.backbone == 'resnet50':
            weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT if self.pretrained_backbone else None
            model = fasterrcnn_resnet50_fpn_v2(weights=weights, weights_backbone=None)
        elif self.backbone == 'resnet50_v1':
            weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT if self.pretrained_backbone else None
            model = fasterrcnn_resnet50_fpn(weights=weights, weights_backbone=None)
        elif self.backbone == 'mobilenet_v3_large':
            weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT if self.pretrained_backbone else None
            model = fasterrcnn_mobilenet_v3_large_fpn(weights=weights, weights_backbone=None)
        else:
            raise ValueError(f"Unsupported backbone: {self.backbone}")

        # Replace box predictor for custom number of classes
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, self.num_classes)

        # Configure RPN
        if hasattr(model, 'rpn'):
            from torchvision.models.detection.rpn import AnchorGenerator
            model.rpn.anchor_generator = AnchorGenerator(
                sizes=self.rpn_sizes,
                aspect_ratios=self.rpn_aspect_ratios * len(self.rpn_sizes)
            )

        # Configure box head
        model.roi_heads.score_thresh = self.box_score_thresh
        model.roi_heads.nms_thresh = self.box_nms_thresh
        model.roi_heads.detections_per_img = self.box_detections_per_img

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

        # Convert to tensor and normalize
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0

        # Normalize with ImageNet stats
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        image_tensor = (image_tensor - mean) / std

        return image_tensor

    def predict(
        self,
        image: Union[np.ndarray, Image.Image, str, Path],
        conf_thres: float = 0.5,
        iou_thres: float = 0.5,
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
        if self.half and device.type == 'cuda':
            img_tensor = img_tensor.half()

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
        iou_thres: float = 0.5,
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
                shapes.append(pil_img.size)  # (w, h)
            elif isinstance(img, Image.Image):
                shapes.append(img.size)
            else:
                h, w = img.shape[:2]
                shapes.append((w, h))

        # Stack tensors
        batch_tensor = torch.stack(img_tensors).to(device)
        if self.half and device.type == 'cuda':
            batch_tensor = batch_tensor.half()

        # Run inference
        start_time = time.perf_counter()

        with torch.no_grad():
            predictions = self.model(batch_tensor)

        total_time = (time.perf_counter() - start_time) * 1000
        per_image_time = total_time / len(images) if images else 0

        # Parse results
        inference_results = []
        for i, (pred, (w, h)) in enumerate(zip(predictions, shapes)):
            detections = self._parse_results(pred, w, h, conf_thres)
            inference_results.append(InferenceResult(
                detections=detections,
                inference_time_ms=per_image_time,
                image_width=w,
                image_height=h,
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

        for box, score, label in zip(boxes, scores, labels):
            x_min, y_min, x_max, y_max = box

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

            # Absolute coordinates (already in pixels)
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

    def train(
        self,
        train_loader,
        val_loader=None,
        epochs: int = 50,
        lr: float = 0.005,
        weight_decay: float = 0.0005,
        momentum: float = 0.9,
        **kwargs
    ) -> Dict[str, Any]:
        """Train the Faster R-CNN model."""
        if self.model is None:
            self.load_model()

        device = self._get_device()
        self.model.to(device)
        self.model.train()

        # Optimizer
        params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.SGD(
            params,
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay
        )

        # LR scheduler
        lr_scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=self.config.get('training', {}).get('lr_step_size', 3),
            gamma=self.config.get('training', {}).get('lr_gamma', 0.1)
        )

        best_mAP = 0.0
        best_epoch = 0

        for epoch in range(epochs):
            # Training loop
            self.model.train()
            epoch_loss = 0.0

            for images, targets in train_loader:
                images = [img.to(device) for img in images]
                targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

                loss_dict = self.model(images, targets)
                losses = sum(loss for loss in loss_dict.values())

                optimizer.zero_grad()
                losses.backward()
                optimizer.step()

                epoch_loss += losses.item()

            lr_scheduler.step()

            # Validation
            if val_loader is not None:
                mAP = self._validate_epoch(val_loader, device)
                if mAP > best_mAP:
                    best_mAP = mAP
                    best_epoch = epoch
                    # Save best model
                    torch.save(self.model.state_dict(), f'models/faster_rcnn/weights/best.pth')

            logger.info(f"Epoch {epoch+1}/{epochs}: Loss={epoch_loss:.4f}, LR={optimizer.param_groups[0]['lr']:.6f}")

        return {
            'best_mAP': best_mAP,
            'best_epoch': best_epoch,
            'final_loss': epoch_loss,
        }

    def _validate_epoch(self, val_loader, device) -> float:
        """Validate for one epoch."""
        self.model.eval()
        # Simplified validation - in practice use proper COCO evaluation
        return 0.0

    def export_onnx(
        self,
        output_path: Union[str, Path],
        input_size: Tuple[int, int] = (640, 640),
        opset: int = 12,
        simplify: bool = True,
        dynamic: bool = False
    ) -> None:
        """Export Faster R-CNN to ONNX (experimental)."""
        if self.model is None:
            self.load_model()

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info(f"Exporting Faster R-CNN to ONNX: {output_path}")

        # Create dummy input
        dummy_input = torch.randn(1, 3, *input_size)
        device = self._get_device()
        dummy_input = dummy_input.to(device)

        # Export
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

        # Simplify if requested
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