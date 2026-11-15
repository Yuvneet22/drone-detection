"""
Detection API endpoints.
"""
import os
import uuid
import time
import logging
from typing import List, Optional
from pathlib import Path

import cv2
import numpy as np
from fastapi import APIRouter, File, UploadFile, Form, HTTPException, BackgroundTasks, Depends, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from src.api.dependencies import get_database, get_current_model
from src.utils.config import get_config
from src.utils.logging import get_logger
from src.detection.base import ModelFactory, InferenceResult
from src.detection.yolo_detector import YOLODetector
from src.detection.faster_rcnn_detector import FasterRCNNDetector
from src.detection.ssd_detector import SSDetector
from src.detection.retinanet_detector import RetinaNetDetector
from src.utils.database import Detection, BoundingBox, MediaType, ModelType, get_db_manager


logger = get_logger(__name__)

router = APIRouter()

# Active model instance
_active_detector = None
_active_model_id = get_config().get('default_model', 'yolo11n')


class DetectionResponse(BaseModel):
    """Response for detection results."""
    job_id: str
    model_id: str
    inference_time_ms: float
    image_width: int
    image_height: int
    num_detections: int
    max_confidence: float
    avg_confidence: float
    detections: List[dict]
    timestamp: float


class ModelListResponse(BaseModel):
    """Response for model list."""
    models: List[dict]
    active_model: str


def get_detector(model_id: str):
    """Get or create detector instance for model."""
    global _active_detector, _active_model_id

    if _active_model_id != model_id or _active_detector is None:
        config = get_config()
        model_config = config.get_model_config(model_id)
        registry_info = model_config['registry_info']
        model_type = registry_info['type']

        # Create detector based on type
        detector = ModelFactory.create(
            model_type=model_type,
            model_id=model_id,
            config=model_config,
            device=config.get('inference.device', 'auto'),
            half=config.get('inference.half_precision', True),
        )

        # Load weights
        weights_path = registry_info.get('weights')
        if weights_path:
            detector.load_model(weights_path)

        _active_detector = detector
        _active_model_id = model_id
        logger.info(f"Switched to model: {model_id} ({model_type})")

    return _active_detector


def _get_model_type(model_id: str) -> ModelType:
    model_config = get_config().get_model_config(model_id)
    return ModelType(model_config['registry_info']['type'])


@router.get("/models", response_model=ModelListResponse)
async def list_models():
    """List all available models."""
    config = get_config()
    main_config = config.load_config("main.yaml")

    models = []
    for model in main_config.get('model_registry', {}).get('models', []):
        models.append({
            'id': model['id'],
            'name': model['name'],
            'type': model['type'],
            'description': model['description'],
            'params_m': model.get('params_m'),
            'flops_b': model.get('flops_b'),
        })

    return ModelListResponse(
        models=models,
        active_model=_active_model_id,
    )


@router.post("/models/{model_id}/select")
async def select_model(model_id: str):
    """Select active model for inference."""
    config = get_config()
    main_config = config.load_config("main.yaml")

    # Validate model exists
    model_found = False
    for model in main_config.get('model_registry', {}).get('models', []):
        if model['id'] == model_id:
            model_found = True
            break

    if not model_found:
        raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")

    # Initialize detector to validate it works
    try:
        detector = get_detector(model_id)
        return {
            "status": "success",
            "message": f"Model {model_id} selected",
            "model_id": model_id,
            "model_type": detector.__class__.__name__,
        }
    except Exception as e:
        logger.error(f"Failed to select model {model_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to load model: {str(e)}")


@router.post("/image", response_model=DetectionResponse)
async def detect_image(
    file: UploadFile = File(...),
    model_id: Optional[str] = Form(None),
    conf_thres: float = Form(0.25),
    iou_thres: float = Form(0.45),
    max_det: int = Form(300),
    save_result: bool = Form(False),
    db: Session = Depends(get_database),
):
    """Detect drones in uploaded image."""
    # Validate file type
    allowed_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in allowed_extensions:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {file_ext}")

    # Get model
    model_id = model_id or _active_model_id
    detector = get_detector(model_id)

    # Save uploaded file temporarily
    job_id = str(uuid.uuid4())
    temp_dir = Path("data/temp")
    temp_dir.mkdir(parents=True, exist_ok=True)
    temp_path = temp_dir / f"{job_id}{file_ext}"

    try:
        content = await file.read()
        with open(temp_path, "wb") as f:
            f.write(content)

        # Run inference
        result: InferenceResult = detector.predict(
            temp_path,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            max_det=max_det,
        )

        # Save to database
        db_manager = get_db_manager()
        session = db_manager.get_session_sync()
        try:
            detection_record = Detection(
                media_type=MediaType.IMAGE,
                source_path=str(temp_path) if save_result else None,
                model_id=model_id,
                model_type=_get_model_type(model_id),
                num_detections=len(result.detections),
                max_confidence=result.get_max_confidence(),
                avg_confidence=result.get_avg_confidence(),
                inference_time_ms=result.inference_time_ms,
            )
            session.add(detection_record)
            session.flush()

            # Save bounding boxes
            for det in result.detections:
                bbox = BoundingBox(
                    detection_id=detection_record.id,
                    class_id=det.class_id,
                    class_name=det.class_name,
                    confidence=det.confidence,
                    x_center=det.x_center,
                    y_center=det.y_center,
                    width=det.width,
                    height=det.height,
                    x_min=det.x_min,
                    y_min=det.y_min,
                    x_max=det.x_max,
                    y_max=det.y_max,
                )
                session.add(bbox)

            session.commit()
            detection_id = detection_record.id
        finally:
            session.close()

        # Clean up temp file if not saving
        if not save_result and temp_path.exists():
            temp_path.unlink()

        return DetectionResponse(
            job_id=job_id,
            model_id=model_id,
            inference_time_ms=result.inference_time_ms,
            image_width=result.image_width,
            image_height=result.image_height,
            num_detections=len(result.detections),
            max_confidence=result.get_max_confidence(),
            avg_confidence=result.get_avg_confidence(),
            detections=[d.to_dict() for d in result.detections],
            timestamp=result.timestamp,
        )

    except Exception as e:
        logger.error(f"Detection failed: {e}")
        if temp_path.exists():
            temp_path.unlink()
        raise HTTPException(status_code=500, detail=f"Detection failed: {str(e)}")


@router.post("/frame", response_model=DetectionResponse)
async def detect_frame(
    file: UploadFile = File(...),
    model_id: Optional[str] = Form(None),
    conf_thres: float = Form(0.25),
    iou_thres: float = Form(0.45),
    max_det: int = Form(100),
):
    """Run stateless inference on one camera frame."""
    content = await file.read(8 * 1024 * 1024 + 1)
    if not content:
        raise HTTPException(status_code=400, detail="No frame data received")
    if len(content) > 8 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Frame exceeds the 8 MB size limit")

    frame = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Uploaded frame is not a valid image")

    selected_model_id = model_id or _active_model_id
    try:
        detector = get_detector(selected_model_id)
        result: InferenceResult = detector.predict(
            frame,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            max_det=max_det,
        )
    except Exception as e:
        logger.exception("Live frame detection failed")
        raise HTTPException(
            status_code=500,
            detail=f"Live frame detection failed: {e}",
        ) from e

    return DetectionResponse(
        job_id="live",
        model_id=selected_model_id,
        inference_time_ms=result.inference_time_ms,
        image_width=result.image_width,
        image_height=result.image_height,
        num_detections=len(result.detections),
        max_confidence=result.get_max_confidence(),
        avg_confidence=result.get_avg_confidence(),
        detections=[d.to_dict() for d in result.detections],
        timestamp=result.timestamp,
    )


@router.post("/video")
async def detect_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    model_id: Optional[str] = Form(None),
    conf_thres: float = Form(0.25),
    iou_thres: float = Form(0.45),
    max_det: int = Form(300),
    sample_rate: int = Form(1),  # Process every Nth frame
    db: Session = Depends(get_database),
):
    """Start video detection job (async)."""
    # Validate file type
    allowed_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in allowed_extensions:
        raise HTTPException(status_code=400, detail=f"Unsupported video format: {file_ext}")

    model_id = model_id or _active_model_id
    job_id = str(uuid.uuid4())

    # Save video file
    temp_dir = Path("data/temp")
    temp_dir.mkdir(parents=True, exist_ok=True)
    video_path = temp_dir / f"{job_id}{file_ext}"

    content = await file.read()
    with open(video_path, "wb") as f:
        f.write(content)

    # Queue background processing
    background_tasks.add_task(
        process_video_job,
        job_id=job_id,
        video_path=str(video_path),
        model_id=model_id,
        conf_thres=conf_thres,
        iou_thres=iou_thres,
        max_det=max_det,
        sample_rate=sample_rate,
    )

    return {
        "job_id": job_id,
        "status": "queued",
        "message": "Video detection job started",
        "check_status_url": f"/api/v1/detect/results/{job_id}",
    }


async def process_video_job(
    job_id: str,
    video_path: str,
    model_id: str,
    conf_thres: float,
    iou_thres: float,
    max_det: int,
    sample_rate: int,
):
    """Background task to process video."""
    import cv2

    try:
        detector = get_detector(model_id)
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            logger.error(f"Failed to open video: {video_path}")
            return

        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        frame_idx = 0
        processed_count = 0

        db_manager = get_db_manager()

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % sample_rate == 0:
                # Run inference
                result = detector.predict(
                    frame,
                    conf_thres=conf_thres,
                    iou_thres=iou_thres,
                    max_det=max_det,
                )

                # Save to database
                session = db_manager.get_session_sync()
                try:
                    detection_record = Detection(
                        media_type=MediaType.VIDEO,
                        source_path=video_path,
                        frame_number=frame_idx,
                        model_id=model_id,
                        model_type=_get_model_type(model_id),
                        num_detections=len(result.detections),
                        max_confidence=result.get_max_confidence(),
                        avg_confidence=result.get_avg_confidence(),
                        inference_time_ms=result.inference_time_ms,
                    )
                    session.add(detection_record)
                    session.flush()

                    for det in result.detections:
                        bbox = BoundingBox(
                            detection_id=detection_record.id,
                            class_id=det.class_id,
                            class_name=det.class_name,
                            confidence=det.confidence,
                            x_center=det.x_center,
                            y_center=det.y_center,
                            width=det.width,
                            height=det.height,
                            x_min=det.x_min,
                            y_min=det.y_min,
                            x_max=det.x_max,
                            y_max=det.y_max,
                        )
                        session.add(bbox)

                    session.commit()
                finally:
                    session.close()

                processed_count += 1

            frame_idx += 1

        cap.release()
        logger.info(f"Video job {job_id} completed: {processed_count} frames processed")

    except Exception as e:
        logger.error(f"Video processing failed for job {job_id}: {e}")


@router.get("/results/{job_id}")
async def get_detection_results(job_id: str, db: Session = Depends(get_database)):
    """Get detection results by job ID."""
    # For now, return latest detections for the model
    # In production, would track by job_id
    db_manager = get_db_manager()
    session = db_manager.get_session_sync()
    try:
        detections = session.query(Detection).order_by(Detection.timestamp.desc()).limit(50).all()

        results = []
        for det in detections:
            bboxes = session.query(BoundingBox).filter(BoundingBox.detection_id == det.id).all()
            results.append({
                "id": det.id,
                "timestamp": det.timestamp.isoformat(),
                "media_type": det.media_type,
                "model_id": det.model_id,
                "frame_number": det.frame_number,
                "num_detections": det.num_detections,
                "max_confidence": det.max_confidence,
                "avg_confidence": det.avg_confidence,
                "inference_time_ms": det.inference_time_ms,
                "bounding_boxes": [
                    {
                        "class_id": b.class_id,
                        "class_name": b.class_name,
                        "confidence": b.confidence,
                        "bbox": [b.x_center, b.y_center, b.width, b.height],
                        "bbox_absolute": [b.x_min, b.y_min, b.x_max, b.y_max],
                    }
                    for b in bboxes
                ],
            })

        return {"job_id": job_id, "results": results}
    finally:
        session.close()


@router.post("/benchmark")
async def benchmark_model(
    model_id: Optional[str] = Form(None),
    num_runs: int = Form(100),
    input_size: str = Form("640,640"),
):
    """Benchmark model inference speed."""
    model_id = model_id or _active_model_id
    detector = get_detector(model_id)

    w, h = map(int, input_size.split(","))

    benchmark_result = detector.benchmark(
        num_runs=num_runs,
        input_size=(w, h),
    )

    return {
        "model_id": model_id,
        "input_size": [w, h],
        "num_runs": num_runs,
        "benchmark": benchmark_result,
    }