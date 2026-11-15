#!/usr/bin/env python3
"""
RetinaNet Training Script for Anti-Drone Detection System
Supports ResNet-50 and ResNet-101 backbones with Focal Loss.
"""

import argparse
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision.models.detection import retinanet_resnet50_fpn_v2, retinanet_resnet101_fpn_v2
from torchvision.models.detection.retinanet import RetinaNetHead

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from src.utils.config import get_config
from src.utils.logging import setup_logging, get_logger


def parse_args():
    parser = argparse.ArgumentParser(description="Train RetinaNet for drone detection")

    # Data arguments
    parser.add_argument("--data", type=str, required=True,
                       help="Path to dataset root (containing train/val directories)")
    parser.add_argument("--train-ann", type=str, default=None,
                       help="Path to training annotations (COCO format)")
    parser.add_argument("--val-ann", type=str, default=None,
                       help="Path to validation annotations (COCO format)")

    # Model arguments
    parser.add_argument("--backbone", type=str, default="resnet50",
                       choices=["resnet50", "resnet101"],
                       help="Backbone architecture")
    parser.add_argument("--pretrained", action="store_true", default=True,
                       help="Use pretrained backbone")
    parser.add_argument("--freeze-backbone", type=int, default=0,
                       help="Number of backbone layers to freeze")
    parser.add_argument("--weights", type=str, default=None,
                       help="Path to pretrained weights to resume/fine-tune")

    # RetinaNet specific
    parser.add_argument("--focal-alpha", type=float, default=0.25,
                       help="Focal loss alpha parameter")
    parser.add_argument("--focal-gamma", type=float, default=2.0,
                       help="Focal loss gamma parameter")
    parser.add_argument("--num-anchors", type=int, default=9,
                       help="Number of anchors per location")

    # Training arguments
    parser.add_argument("--epochs", type=int, default=50,
                       help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=8,
                       help="Batch size per GPU")
    parser.add_argument("--lr", type=float, default=0.005,
                       help="Initial learning rate")
    parser.add_argument("--momentum", type=float, default=0.9,
                       help="SGD momentum")
    parser.add_argument("--weight-decay", type=float, default=0.0005,
                       help="Weight decay")
    parser.add_argument("--lr-scheduler", type=str, default="multistep",
                       choices=["step", "cosine", "multistep"],
                       help="Learning rate scheduler")
    parser.add_argument("--lr-milestones", type=int, nargs="+", default=[20, 35],
                       help="Milestones for multistep scheduler")
    parser.add_argument("--lr-gamma", type=float, default=0.1,
                       help="Gamma for scheduler")
    parser.add_argument("--warmup-epochs", type=int, default=5,
                       help="Warmup epochs")

    # Optimization
    parser.add_argument("--mixed-precision", action="store_true", default=True,
                       help="Use mixed precision training")
    parser.add_argument("--grad-accumulation", type=int, default=1,
                       help="Gradient accumulation steps")
    parser.add_argument("--clip-grad-norm", type=float, default=10.0,
                       help="Gradient clipping norm")

    # Hardware
    parser.add_argument("--device", type=str, default="auto",
                       help="Device (auto, cuda, cpu)")
    parser.add_argument("--num-workers", type=int, default=4,
                       help="DataLoader workers")
    parser.add_argument("--pin-memory", action="store_true", default=True,
                       help="Pin memory for DataLoader")

    # Logging & Checkpointing
    parser.add_argument("--project", type=str, default="drone_detection",
                       help="Project name")
    parser.add_argument("--name", type=str, default=None,
                       help="Run name")
    parser.add_argument("--save-period", type=int, default=10,
                       help="Save checkpoint every N epochs")
    parser.add_argument("--eval-period", type=int, default=1,
                       help="Evaluate every N epochs")
    parser.add_argument("--log-dir", type=str, default="runs/train",
                       help="TensorBoard log directory")
    parser.add_argument("--wandb", action="store_true", default=False,
                       help="Use Weights & Biases logging")
    parser.add_argument("--wandb-project", type=str, default="drone-detection",
                       help="W&B project name")

    # Resume
    parser.add_argument("--resume", action="store_true", default=False,
                       help="Resume from last checkpoint")
    parser.add_argument("--resume-weights", type=str, default=None,
                       help="Specific checkpoint to resume from")

    # Augmentation
    parser.add_argument("--aug-level", type=str, default="medium",
                       choices=["light", "medium", "heavy"],
                       help="Augmentation level")

    return parser.parse_args()


class FocalLoss(nn.Module):
    """Focal Loss for RetinaNet."""

    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        """
        inputs: [N, num_classes, H, W] or [N, num_anchors, num_classes]
        targets: [N, num_classes, H, W] or [N, num_anchors, num_classes] (one-hot)
        """
        # For classification logits
        if inputs.dim() == 4:
            # [N, C, H, W] -> [N, H*W, C]
            N, C, H, W = inputs.shape
            inputs = inputs.permute(0, 2, 3, 1).reshape(N, -1, C)
            targets = targets.permute(0, 2, 3, 1).reshape(N, -1, C)

        # Compute softmax
        probs = F.softmax(inputs, dim=-1)

        # Get target class probabilities
        targets_idx = targets.argmax(dim=-1)
        probs_true = probs.gather(-1, targets_idx.unsqueeze(-1)).squeeze(-1)

        # Focal weight
        focal_weight = (1 - probs_true) ** self.gamma

        # Alpha weight
        alpha_weight = targets * self.alpha + (1 - targets) * (1 - self.alpha)
        alpha_weight = alpha_weight.gather(-1, targets_idx.unsqueeze(-1)).squeeze(-1)

        # Cross entropy
        ce = F.cross_entropy(inputs.reshape(-1, inputs.size(-1)), targets_idx.reshape(-1), reduction='none')
        ce = ce.reshape_as(targets_idx)

        # Focal loss
        loss = alpha_weight * focal_weight * ce

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss


class DroneDataset(torch.utils.data.Dataset):
    """COCO format dataset for drone detection."""

    def __init__(self, root, ann_file, transforms=None):
        from pycocotools.coco import COCO
        self.root = Path(root)
        self.coco = COCO(ann_file)
        self.ids = list(sorted(self.coco.imgs.keys()))
        self.transforms = transforms

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        coco = self.coco
        img_id = self.ids[idx]
        ann_ids = coco.getAnnIds(imgIds=img_id)
        anns = coco.loadAnns(ann_ids)

        # Load image
        img_info = coco.loadImgs(img_id)[0]
        img_path = self.root / img_info["file_name"]

        import cv2
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Prepare targets
        boxes = []
        labels = []
        areas = []
        iscrowd = []

        for ann in anns:
            x, y, w, h = ann["bbox"]
            boxes.append([x, y, x + w, y + h])
            labels.append(ann["category_id"])
            areas.append(ann["area"])
            iscrowd.append(ann.get("iscrowd", 0))

        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)
        areas = torch.as_tensor(areas, dtype=torch.float32)
        iscrowd = torch.as_tensor(iscrowd, dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([img_id]),
            "area": areas,
            "iscrowd": iscrowd,
        }

        if self.transforms:
            img, target = self.transforms(img, target)

        return img, target


def get_transforms(train=True, aug_level="medium"):
    """Get augmentation transforms."""
    import torchvision.transforms.v2 as T

    transforms = []

    # Convert to tensor
    transforms.append(T.ToImage())
    transforms.append(T.ToDtype(torch.float32, scale=True))

    if train:
        if aug_level == "light":
            transforms.extend([
                T.RandomHorizontalFlip(p=0.5),
                T.RandomVerticalFlip(p=0.1),
            ])
        elif aug_level == "medium":
            transforms.extend([
                T.RandomHorizontalFlip(p=0.5),
                T.RandomVerticalFlip(p=0.1),
                T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
                T.RandomResizedCrop(size=(640, 640), scale=(0.8, 1.0), ratio=(0.8, 1.2)),
            ])
        elif aug_level == "heavy":
            transforms.extend([
                T.RandomHorizontalFlip(p=0.5),
                T.RandomVerticalFlip(p=0.2),
                T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.2),
                T.RandomResizedCrop(size=(640, 640), scale=(0.5, 1.0), ratio=(0.5, 2.0)),
                T.RandomRotation(degrees=30),
                T.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
                T.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
            ])

    # Normalize
    transforms.append(T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]))

    return T.Compose(transforms)


def collate_fn(batch):
    """Collate function for DataLoader."""
    return tuple(zip(*batch))


def build_model(num_classes, backbone="resnet50", pretrained=True, freeze_backbone=0,
                focal_alpha=0.25, focal_gamma=2.0):
    """Build RetinaNet model."""
    if backbone == "resnet50":
        model = retinanet_resnet50_fpn_v2(weights="DEFAULT" if pretrained else None)
    elif backbone == "resnet101":
        model = retinanet_resnet101_fpn_v2(weights="DEFAULT" if pretrained else None)
    else:
        raise ValueError(f"Unknown backbone: {backbone}")

    # Replace classification head
    in_channels = 256  # FPN output channels
    num_anchors = model.head.classification_head.conv[0].out_channels // num_classes
    model.head = RetinaNetHead(in_channels, num_anchors, num_classes)

    # Freeze backbone layers if requested
    if freeze_backbone > 0:
        for i, (name, param) in enumerate(model.backbone.named_parameters()):
            if i < freeze_backbone:
                param.requires_grad = False

    return model


def train_one_epoch(model, optimizer, data_loader, device, epoch,
                   scaler=None, grad_accumulation=1, clip_grad_norm=10.0,
                   logger=None, writer=None, log_interval=50):
    """Train for one epoch."""
    model.train()

    total_loss = 0
    total_loss_class = 0
    total_loss_bbox = 0

    num_batches = len(data_loader)

    for i, (images, targets) in enumerate(data_loader):
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        # Forward pass with mixed precision
        if scaler is not None:
            with torch.amp.autocast(device_type="cuda"):
                loss_dict = model(images, targets)
                losses = sum(loss for loss in loss_dict.values())
        else:
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

        # Scale loss for gradient accumulation
        losses = losses / grad_accumulation

        # Backward pass
        if scaler is not None:
            scaler.scale(losses).backward()
        else:
            losses.backward()

        # Gradient accumulation step
        if (i + 1) % grad_accumulation == 0 or (i + 1) == num_batches:
            if scaler is not None:
                if clip_grad_norm > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                if clip_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
                optimizer.step()
            optimizer.zero_grad()

        # Accumulate losses
        total_loss += losses.item() * grad_accumulation
        total_loss_class += loss_dict.get("classification", torch.tensor(0)).item()
        total_loss_bbox += loss_dict.get("bbox_regression", torch.tensor(0)).item()

        # Logging
        if i % log_interval == 0 and logger:
            lr = optimizer.param_groups[0]["lr"]
            logger.info(
                f"Epoch [{epoch}] [{i}/{num_batches}] "
                f"Loss: {losses.item() * grad_accumulation:.4f} "
                f"(cls: {loss_dict.get('classification', torch.tensor(0)).item():.4f}, "
                f"bbox: {loss_dict.get('bbox_regression', torch.tensor(0)).item():.4f}) "
                f"LR: {lr:.6f}"
            )

            if writer:
                step = epoch * num_batches + i
                writer.add_scalar("train/loss", losses.item() * grad_accumulation, step)
                writer.add_scalar("train/loss_class", loss_dict.get("classification", torch.tensor(0)).item(), step)
                writer.add_scalar("train/loss_bbox", loss_dict.get("bbox_regression", torch.tensor(0)).item(), step)
                writer.add_scalar("train/lr", lr, step)

    avg_loss = total_loss / num_batches
    return {
        "loss": avg_loss,
        "loss_class": total_loss_class / num_batches,
        "loss_bbox": total_loss_bbox / num_batches,
    }


@torch.no_grad()
def evaluate(model, data_loader, device, logger=None):
    """Evaluate model on validation set."""
    model.eval()

    from pycocotools.cocoeval import COCOeval
    from pycocotools.coco import COCO

    coco_gt = data_loader.dataset.coco
    results = []

    for images, targets in data_loader:
        images = [img.to(device) for img in images]

        outputs = model(images)

        for target, output in zip(targets, outputs):
            image_id = target["image_id"].item()

            boxes = output["boxes"].cpu().numpy()
            scores = output["scores"].cpu().numpy()
            labels = output["labels"].cpu().numpy()

            for box, score, label in zip(boxes, scores, labels):
                x1, y1, x2, y2 = box
                w, h = x2 - x1, y2 - y1
                results.append({
                    "image_id": image_id,
                    "category_id": int(label),
                    "bbox": [float(x1), float(y1), float(w), float(h)],
                    "score": float(score),
                })

    if results:
        coco_dt = coco_gt.loadRes(results)
        coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

        metrics = {
            "mAP": coco_eval.stats[0],
            "mAP50": coco_eval.stats[1],
            "mAP75": coco_eval.stats[2],
            "mAP_small": coco_eval.stats[3],
            "mAP_medium": coco_eval.stats[4],
            "mAP_large": coco_eval.stats[5],
            "AR1": coco_eval.stats[6],
            "AR10": coco_eval.stats[7],
            "AR100": coco_eval.stats[8],
            "AR_small": coco_eval.stats[9],
            "AR_medium": coco_eval.stats[10],
            "AR_large": coco_eval.stats[11],
        }
    else:
        metrics = {k: 0.0 for k in ["mAP", "mAP50", "mAP75", "mAP_small", "mAP_medium", "mAP_large",
                                     "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large"]}

    if logger:
        logger.info(f"Validation mAP: {metrics['mAP']:.4f}, mAP50: {metrics['mAP50']:.4f}")

    return metrics


def main():
    args = parse_args()

    # Setup logging
    log_file = Path(args.log_dir) / args.project / (args.name or "retinanet") / "train.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    setup_logging(log_file=log_file, level="INFO")
    logger = get_logger(__name__)

    logger.info("=" * 60)
    logger.info("RetinaNet Training for Drone Detection")
    logger.info("=" * 60)
    logger.info(f"Arguments: {vars(args)}")

    # Device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    logger.info(f"Using device: {device}")

    # TensorBoard
    writer = SummaryWriter(log_dir=Path(args.log_dir) / args.project / (args.name or "retinanet"))

    # W&B
    if args.wandb:
        import wandb
        wandb.init(project=args.wandb_project, name=args.name or "retinanet", config=vars(args))

    # Data
    logger.info("Loading datasets...")
    train_transforms = get_transforms(train=True, aug_level=args.aug_level)
    val_transforms = get_transforms(train=False)

    data_root = Path(args.data)

    if args.train_ann:
        train_ann = args.train_ann
    else:
        train_ann = data_root / "train" / "annotations.json"
        if not train_ann.exists():
            train_ann = data_root / "annotations" / "train.json"

    if args.val_ann:
        val_ann = args.val_ann
    else:
        val_ann = data_root / "val" / "annotations.json"
        if not val_ann.exists():
            val_ann = data_root / "annotations" / "val.json"

    train_dataset = DroneDataset(data_root / "train", train_ann, train_transforms)
    val_dataset = DroneDataset(data_root / "val", val_ann, val_transforms)

    logger.info(f"Train samples: {len(train_dataset)}")
    logger.info(f"Val samples: {len(val_dataset)}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        collate_fn=collate_fn,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        collate_fn=collate_fn,
    )

    # Model
    num_classes = 2  # background + drone
    model = build_model(
        num_classes, args.backbone, args.pretrained, args.freeze_backbone,
        args.focal_alpha, args.focal_gamma
    )
    model.to(device)

    # Load weights if provided
    start_epoch = 0
    best_map = 0.0

    if args.resume_weights:
        logger.info(f"Loading weights from {args.resume_weights}")
        checkpoint = torch.load(args.resume_weights, map_location=device)
        model.load_state_dict(checkpoint["model"])
        if "optimizer" in checkpoint:
            pass

    # Optimizer
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(
        params,
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )

    # Load optimizer state if resuming
    if args.resume_weights and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = checkpoint.get("epoch", 0) + 1
        best_map = checkpoint.get("best_map", 0.0)
        logger.info(f"Resumed from epoch {start_epoch}, best mAP: {best_map:.4f}")

    # Scheduler
    if args.lr_scheduler == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=10, gamma=args.lr_gamma
        )
    elif args.lr_scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs
        )
    elif args.lr_scheduler == "multistep":
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=args.lr_milestones, gamma=args.lr_gamma
        )

    # Warmup scheduler
    if args.warmup_epochs > 0:
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.01, total_iters=args.warmup_epochs
        )

    # Mixed precision
    scaler = torch.amp.GradScaler("cuda") if args.mixed_precision and device.type == "cuda" else None

    # Checkpoint directory
    save_dir = Path(args.log_dir) / args.project / (args.name or "retinanet") / "weights"
    save_dir.mkdir(parents=True, exist_ok=True)

    # Training loop
    logger.info("Starting training...")
    start_time = time.time()

    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.time()

        # Train
        train_metrics = train_one_epoch(
            model, optimizer, train_loader, device, epoch,
            scaler=scaler,
            grad_accumulation=args.grad_accumulation,
            clip_grad_norm=args.clip_grad_norm,
            logger=logger,
            writer=writer,
        )

        # Step scheduler
        if epoch < args.warmup_epochs and args.warmup_epochs > 0:
            warmup_scheduler.step()
        else:
            scheduler.step()

        # Evaluate
        if (epoch + 1) % args.eval_period == 0:
            val_metrics = evaluate(model, val_loader, device, logger)

            if writer:
                writer.add_scalar("val/mAP", val_metrics["mAP"], epoch)
                writer.add_scalar("val/mAP50", val_metrics["mAP50"], epoch)

            if args.wandb:
                import wandb
                wandb.log({**{f"val/{k}": v for k, v in val_metrics.items()}, "epoch": epoch})

            # Save best model
            if val_metrics["mAP"] > best_map:
                best_map = val_metrics["mAP"]
                torch.save({
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "best_map": best_map,
                    "args": vars(args),
                }, save_dir / "best.pth")
                logger.info(f"Saved best model (mAP: {best_map:.4f})")

        # Periodic checkpoint
        if (epoch + 1) % args.save_period == 0:
            torch.save({
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_map": best_map,
                "args": vars(args),
            }, save_dir / f"epoch_{epoch}.pth")

        # Always save last
        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_map": best_map,
            "args": vars(args),
        }, save_dir / "last.pth")

        epoch_time = time.time() - epoch_start
        logger.info(f"Epoch {epoch} completed in {epoch_time:.1f}s")

    total_time = time.time() - start_time
    logger.info(f"Training completed in {total_time/3600:.2f} hours")
    logger.info(f"Best mAP: {best_map:.4f}")

    if writer:
        writer.close()

    if args.wandb:
        import wandb
        wandb.finish()


if __name__ == "__main__":
    main()