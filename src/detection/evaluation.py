"""Shared local COCO evaluation for the API and command-line tools."""

import json
import math
import platform
from pathlib import Path

from PIL import Image


def evaluate_checkpoint(model_id, weights, dataset, split, *, annotation=None,
                        device="cpu", size=640, conf=0.001, iou=0.6, max_det=300):
    from src.detection import faster_rcnn_detector, retinanet_detector, ssd_detector, yolo_detector
    from src.detection.base import ModelFactory
    from src.utils.config import get_config

    weights = Path(weights)
    if not weights.is_file() or weights.stat().st_size == 0:
        raise ValueError(f"Local checkpoint missing or empty: {weights}")
    if size <= 0 or max_det <= 0 or not 0 <= conf <= 1 or not 0 <= iou <= 1:
        raise ValueError("Input size and max detections must be positive; thresholds must be within [0, 1]")
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unsupported dataset split: {split}")
    root = (Path(dataset) / split).resolve()
    candidates = [root / "annotations.json", Path(dataset) / "annotations" / f"{split}.json"]
    annotation = Path(annotation) if annotation else next((p for p in candidates if p.is_file()), candidates[0])
    if not annotation.is_file():
        raise ValueError(f"Labelled COCO split missing: {annotation}")
    data = json.loads(annotation.read_text(encoding="utf-8"))
    categories = data.get("categories", [])
    images = data.get("images", [])
    labels = data.get("annotations", [])
    if not images or not labels or not categories:
        raise ValueError("COCO evaluation requires images, classes and ground-truth boxes")
    category_ids = {row["name"].casefold(): row["id"] for row in categories}
    valid_categories = set(category_ids.values())
    image_by_id = {row["id"]: row for row in images}
    if len(category_ids) != len(categories) or len(valid_categories) != len(categories) or len(image_by_id) != len(images):
        raise ValueError("Duplicate COCO image or category identifiers")
    if len({row["id"] for row in labels}) != len(labels) or not any(not row.get("iscrowd") for row in labels):
        raise ValueError("COCO requires unique annotation IDs and at least one non-crowd box")
    for row in labels:
        box = row.get("bbox", [])
        image = image_by_id.get(row["image_id"])
        if (image is None or row["category_id"] not in valid_categories or len(box) != 4
                or not all(math.isfinite(v) for v in box) or min(box[:2]) < 0
                or min(box[2:]) <= 0 or box[0] + box[2] > image["width"] + 1e-3
                or box[1] + box[3] > image["height"] + 1e-3):
            raise ValueError(f"Invalid COCO annotation: {row.get('id')}")
        row.setdefault("area", box[2] * box[3])
        row.setdefault("iscrowd", 0)

    import torch
    config = get_config().get_model_config(model_id)
    kind = config["registry_info"]["type"]
    config = {**config, "model": {**config["model"], "pretrained_backbone": False}}
    if kind == "retinanet":
        raise ValueError("RetinaNet evaluation unavailable: repository post-processing does not decode predictions")
    names = config["model"].get("class_names", [])
    config["class_names"] = names
    device = ("cuda" if torch.cuda.is_available() else "cpu") if str(device) == "auto" else str(device)
    detector = ModelFactory.create(kind, model_id, config, device=device, half=False)
    detector.half = False
    detector.load_model(weights.resolve())
    available = {name.casefold() for name in detector.class_names}
    if missing := category_ids.keys() - available:
        raise ValueError("Checkpoint class mapping is missing: " + ", ".join(sorted(missing)))
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError as exc:
        raise RuntimeError("Install pycocotools in the evaluation environment to score COCO annotations") from exc

    predictions = []
    for row in images:
        path = (root / row["file_name"]).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Labelled image missing or outside the split: {row['file_name']}")
        with Image.open(path) as image:
            if image.size != (row["width"], row["height"]):
                raise ValueError(f"Image dimensions differ from annotations: {row['file_name']}")
            rgb = image.convert("RGB")
        if kind == "yolo":
            import numpy as np
            result = detector._ultralytics_model.predict(
                np.asarray(rgb)[:, :, ::-1].copy(), imgsz=size, device=device,
                conf=conf, iou=iou, max_det=max_det, verbose=False, **yolo_detector.prediction_precision_options(False),
            )[0]
            boxes = result.boxes.xyxy.cpu().tolist()
            classes = [result.names[int(index)] for index in result.boxes.cls.cpu().tolist()]
            scores = result.boxes.conf.cpu().tolist()
        else:
            from torchvision.transforms.functional import to_tensor
            model = detector.model
            if kind == "faster_rcnn":
                model.roi_heads.score_thresh = conf
                model.roi_heads.nms_thresh = iou
                model.roi_heads.detections_per_img = max_det
            else:
                model.score_thresh, model.nms_thresh, model.detections_per_img = conf, iou, max_det
            with torch.inference_mode():
                result = model([to_tensor(rgb).to(device)])[0]
            boxes = result["boxes"].cpu().tolist()
            classes = [detector.class_names[index] for index in result["labels"].cpu().tolist()]
            scores = result["scores"].cpu().tolist()
        for (x1, y1, x2, y2), name, score in zip(boxes, classes, scores):
            category = category_ids.get(name.casefold())
            if category is not None:
                predictions.append({
                    "image_id": row["id"], "category_id": category,
                    "bbox": [x1, y1, x2 - x1, y2 - y1], "score": score,
                })

    ground_truth = COCO()
    ground_truth.dataset = data
    ground_truth.createIndex()
    if predictions:
        inferred = ground_truth.loadRes(predictions)
    else:
        inferred = COCO()
        inferred.dataset = {**data, "annotations": []}
        inferred.createIndex()
    scorer = COCOeval(ground_truth, inferred, "bbox")
    scorer.evaluate()
    scorer.accumulate()
    scorer.summarize()
    if min(scorer.stats[:2]) < 0:
        raise ValueError("COCO scoring returned unavailable AP")
    matching = [row for row in scorer.evalImgs if row and row["aRng"] == scorer.params.areaRng[0]]
    tp = sum(int(((row["dtMatches"][0] > 0) & (row["dtIgnore"][0] == 0)).sum()) for row in matching)
    detected = sum(int((row["dtIgnore"][0] == 0).sum()) for row in matching)
    annotated = sum(int((row["gtIgnore"] == 0).sum()) for row in matching)
    precision = tp / detected if detected else None
    recall = tp / annotated if annotated else None
    f1 = (2 * precision * recall / (precision + recall) if precision + recall else 0.0
          ) if precision is not None and recall is not None else None
    return {
        "mAP50": float(scorer.stats[1]), "mAP50_95": float(scorer.stats[0]),
        "precision": precision, "recall": recall, "f1_score": f1,
        "model_size_mb": weights.stat().st_size / 1e6,
        "evaluation": {"source": "local_coco_v1", "split": split, "images": len(images),
                       "annotation": str(annotation), "device": device, "host": platform.platform(),
                       "cpu": platform.processor(), "torch": torch.__version__, "batch_size": 1,
                       "input_size": size if kind == "yolo" else "model native",
                       "confidence": conf, "nms_iou": iou, "max_det": max_det, "coco_max_det": 100},
        "predictions": predictions,
    }
