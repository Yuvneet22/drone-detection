"""
RetinaNet detector implementation with Focal Loss.
Custom implementation using PyTorch and torchvision components.
"""
from typing import List, Union, Optional, Dict, Any, Tuple
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, resnet101, resnet152, ResNet50_Weights, ResNet101_Weights, ResNet152_Weights
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.ops import boxes as box_ops
from PIL import Image

from src.detection.base import BaseDetector, DetectionResult, InferenceResult, ModelFactory
from src.utils.logging import get_logger


logger = get_logger(__name__)


class FocalLoss(nn.Module):
    """Focal Loss for dense object detection."""

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = 'mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: (N, C, H, W) logits
            targets: (N, C, H, W) one-hot encoded targets
        """
        ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        p_t = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - p_t) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


class RetinaNetHead(nn.Module):
    """RetinaNet classification and regression heads."""

    def __init__(self, in_channels: int, num_anchors: int, num_classes: int, num_convs: int = 4):
        super().__init__()
        self.num_classes = num_classes
        self.num_anchors = num_anchors

        # Classification subnet
        cls_convs = []
        for _ in range(num_convs):
            cls_convs.append(nn.Conv2d(in_channels, in_channels, 3, padding=1))
            cls_convs.append(nn.ReLU(inplace=True))
        self.cls_convs = nn.Sequential(*cls_convs)
        self.cls_logits = nn.Conv2d(in_channels, num_anchors * num_classes, 3, padding=1)

        # Regression subnet
        reg_convs = []
        for _ in range(num_convs):
            reg_convs.append(nn.Conv2d(in_channels, in_channels, 3, padding=1))
            reg_convs.append(nn.ReLU(inplace=True))
        self.reg_convs = nn.Sequential(*reg_convs)
        self.bbox_reg = nn.Conv2d(in_channels, num_anchors * 4, 3, padding=1)

        # Initialize
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

        # Initialize classification head bias for focal loss
        prior_prob = 0.01
        bias_value = -np.log((1 - prior_prob) / prior_prob)
        nn.init.constant_(self.cls_logits.bias, bias_value)

    def forward(self, features: List[torch.Tensor]) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        cls_logits = []
        bbox_reg = []

        for feature in features:
            cls_feat = self.cls_convs(feature)
            reg_feat = self.reg_convs(feature)

            cls_logits.append(self.cls_logits(cls_feat))
            bbox_reg.append(self.bbox_reg(reg_feat))

        return cls_logits, bbox_reg


class FeaturePyramidNetwork(nn.Module):
    """Feature Pyramid Network for RetinaNet."""

    def __init__(self, in_channels_list: List[int], out_channels: int):
        super().__init__()
        self.inner_blocks = nn.ModuleList()
        self.layer_blocks = nn.ModuleList()

        for in_channels in in_channels_list:
            inner_block = nn.Conv2d(in_channels, out_channels, 1)
            layer_block = nn.Conv2d(out_channels, out_channels, 3, padding=1)
            self.inner_blocks.append(inner_block)
            self.layer_blocks.append(layer_block)

        # Top-down blocks
        self.top_blocks = nn.ModuleList()
        for _ in range(len(in_channels_list) - 1):
            self.top_blocks.append(nn.Conv2d(out_channels, out_channels, 3, padding=1))

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, features: List[torch.Tensor]) -> List[torch.Tensor]:
        # Bottom-up
        last_inner = self.inner_blocks[-1](features[-1])
        results = [self.layer_blocks[-1](last_inner)]

        # Top-down
        for i in range(len(features) - 2, -1, -1):
            inner_lateral = self.inner_blocks[i](features[i])
            feat_shape = inner_lateral.shape[-2:]
            inner_top_down = F.interpolate(last_inner, size=feat_shape, mode='nearest')
            last_inner = inner_lateral + inner_top_down
            results.insert(0, self.layer_blocks[i](last_inner))

        return results


class RetinaNet(nn.Module):
    """RetinaNet model."""

    def __init__(
        self,
        backbone: nn.Module,
        fpn: FeaturePyramidNetwork,
        head: RetinaNetHead,
        anchor_generator: AnchorGenerator,
        num_classes: int,
    ):
        super().__init__()
        self.backbone = backbone
        self.fpn = fpn
        self.head = head
        self.anchor_generator = anchor_generator
        self.num_classes = num_classes

        # Inference parameters
        self.score_thresh = 0.05
        self.nms_thresh = 0.5
        self.detections_per_img = 100

    def forward(self, images: List[torch.Tensor], targets: Optional[List[Dict]] = None):
        # Extract backbone features
        features = self.backbone(images)

        # FPN
        fpn_features = self.fpn(features)

        # Head
        cls_logits, bbox_reg = self.head(fpn_features)

        # Generate anchors
        anchors = self.anchor_generator(images, fpn_features)

        if self.training:
            return self._compute_loss(cls_logits, bbox_reg, anchors, targets)
        else:
            return self._postprocess(cls_logits, bbox_reg, anchors, images)

    def _compute_loss(self, cls_logits, bbox_reg, anchors, targets):
        # Simplified loss computation for training
        # In practice, use proper matching and encoding
        pass

    def _postprocess(self, cls_logits, bbox_reg, anchors, images):
        detections = []

        for i, (cls_logit, bbox_reg_i, anchor_i, image) in enumerate(
            zip(cls_logits, bbox_reg, anchors, images)
        ):
            # Decode predictions
            pred_boxes = self._decode_boxes(bbox_reg_i, anchor_i)
            pred_scores = torch.sigmoid(cls_logit)

            # Filter and NMS per class
            detections.append(self._filter_detections(pred_boxes, pred_scores, image.shape[-2:]))

        return detections

    def _decode_boxes(self, bbox_reg, anchors):
        # Decode bbox regression to absolute coordinates
        # bbox_reg: (N, A*4, H, W) -> (N, H*W*A, 4)
        # anchors: list of (H*W*A, 4)
        pass

    def _filter_detections(self, boxes, scores, image_shape):
        # Apply score threshold, NMS, top-k
        pass


@ModelFactory.register("retinanet")
class RetinaNetDetector(BaseDetector):
    """RetinaNet detector with custom implementation."""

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
        self.backbone_name = model_config.get('backbone', 'resnet50')
        self.pretrained_backbone = model_config.get('pretrained_backbone', True)
        self.fpn_out_channels = model_config.get('fpn_out_channels', 256)
        self.min_level = model_config.get('min_level', 3)
        self.max_level = model_config.get('max_level', 7)
        self.num_convs = model_config.get('num_conv', 4)
        self.prior_prob = model_config.get('prior_prob', 0.01)

        # Loss settings
        self.focal_loss_alpha = model_config.get('focal_loss_alpha', 0.25)
        self.focal_loss_gamma = model_config.get('focal_loss_gamma', 2.0)
        self.box_reg_loss_type = model_config.get('box_reg_loss_type', 'giou')

        # Anchor settings
        anchor_config = model_config.get('anchor_generator', {})
        self.anchor_sizes = anchor_config.get('sizes', [[32], [64], [128], [256], [512]])
        self.anchor_aspect_ratios = anchor_config.get('aspect_ratios', [[0.5, 1.0, 2.0]])
        self.anchor_strides = anchor_config.get('strides', [8, 16, 32, 64, 128])

        # Inference config
        inf_config = config.get('inference', {})
        self.default_conf = inf_config.get('score_thresh', 0.5)
        self.default_iou = inf_config.get('nms_thresh', 0.5)
        self.default_max_det = inf_config.get('detections_per_img', 100)

        # Matcher settings
        self.fg_iou_thresh = model_config.get('fg_iou_thresh', 0.5)
        self.bg_iou_thresh = model_config.get('bg_iou_thresh', 0.4)

        # Build model components
        self._build_model()

    def _build_model(self):
        """Build the RetinaNet model architecture."""
        # Backbone
        if self.backbone_name == 'resnet50':
            weights = ResNet50_Weights.DEFAULT if self.pretrained_backbone else None
            backbone = resnet50(weights=weights)
            in_channels_list = [256, 512, 1024, 2048]  # C3, C4, C5
        elif self.backbone_name == 'resnet101':
            weights = ResNet101_Weights.DEFAULT if self.pretrained_backbone else None
            backbone = resnet101(weights=weights)
            in_channels_list = [256, 512, 1024, 2048]
        elif self.backbone_name == 'resnet152':
            weights = ResNet152_Weights.DEFAULT if self.pretrained_backbone else None
            backbone = resnet152(weights=weights)
            in_channels_list = [256, 512, 1024, 2048]
        else:
            raise ValueError(f"Unsupported backbone: {self.backbone_name}")

        # Remove final layers (avgpool, fc)
        self.backbone = nn.Sequential(*list(backbone.children())[:-2])

        # FPN
        self.fpn = FeaturePyramidNetwork(in_channels_list, self.fpn_out_channels)

        # Anchor generator
        self.anchor_generator = AnchorGenerator(
            sizes=self.anchor_sizes,
            aspect_ratios=self.anchor_aspect_ratios * len(self.anchor_sizes),
        )

        # Head
        num_anchors = self.anchor_generator.num_anchors_per_location()[0]
        self.head = RetinaNetHead(
            in_channels=self.fpn_out_channels,
            num_anchors=num_anchors,
            num_classes=self.num_classes,
            num_convs=self.num_convs,
        )

        # Full model
        self.model = RetinaNet(
            backbone=self.backbone,
            fpn=self.fpn,
            head=self.head,
            anchor_generator=self.anchor_generator,
            num_classes=self.num_classes,
        )

        # Set inference parameters
        self.model.score_thresh = self.default_conf
        self.model.nms_thresh = self.default_iou
        self.model.detections_per_img = self.default_max_det

    def load_model(self, weights_path: Optional[Union[str, Path]] = None) -> None:
        """Load model weights."""
        if self.model is None:
            self._build_model()

        if weights_path is not None:
            weights_path = Path(weights_path)
            if weights_path.exists():
                logger.info(f"Loading RetinaNet weights from {weights_path}")
                state_dict = torch.load(weights_path, map_location='cpu')
                self.model.load_state_dict(state_dict, strict=False)
            else:
                logger.warning(f"Weights file not found: {weights_path}")

        self.model.to(self._get_device())
        self.model.eval()

        logger.info(f"RetinaNet model loaded: {self.backbone_name}")

    def _get_device(self) -> torch.device:
        if self.device == "auto":
            if torch.cuda.is_available():
                return torch.device('cuda')
            elif torch.backends.mps.is_available():
                return torch.device('mps')
            else:
                return torch.device('cpu')
        return torch.device(self.device)

    def _prepare_image(self, image: Union[np.ndarray, Image.Image, str, Path]) -> torch.Tensor:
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

        # Update inference params
        self.model.score_thresh = conf_thres
        self.model.nms_thresh = iou_thres
        self.model.detections_per_img = max_det

        # Run inference
        start_time = time.perf_counter()

        with torch.no_grad():
            predictions = self.model([img_tensor])

        inference_time = (time.perf_counter() - start_time) * 1000

        # Parse results (simplified - would need proper postprocessing)
        detections = self._parse_results(predictions[0], w, h, conf_thres)

        return InferenceResult(
            detections=detections,
            inference_time_ms=inference_time,
            image_width=w,
            image_height=h,
            model_id=self.model_id,
            metadata={
                'backbone': self.backbone_name,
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

        batch_tensor = torch.stack(img_tensors).to(device)

        self.model.score_thresh = conf_thres
        self.model.nms_thresh = iou_thres
        self.model.detections_per_img = max_det

        start_time = time.perf_counter()

        with torch.no_grad():
            predictions = self.model(batch_tensor)

        total_time = (time.perf_counter() - start_time) * 1000
        per_image_time = total_time / len(images) if images else 0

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
                    'backbone': self.backbone_name,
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
        """Parse predictions - placeholder for proper implementation."""
        # This is a simplified parser - full implementation would decode
        # anchor-based predictions and apply NMS
        detections = []

        # For now, return empty - full implementation requires proper
        # anchor decoding and post-processing
        logger.warning("RetinaNet post-processing not fully implemented")

        return detections

    def export_onnx(
        self,
        output_path: Union[str, Path],
        input_size: Tuple[int, int] = (640, 640),
        opset: int = 12,
        simplify: bool = True,
        dynamic: bool = False
    ) -> None:
        if self.model is None:
            self.load_model()

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info(f"Exporting RetinaNet to ONNX: {output_path}")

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