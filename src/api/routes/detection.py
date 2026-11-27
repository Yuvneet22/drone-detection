"""
Detection API endpoints.
"""
import os
import uuid
import shutil
import subprocess
import math
import json
from contextlib import suppress
from threading import Lock

import anyio
import time
import logging
from typing import List, Optional
from pathlib import Path

import cv2
import numpy as np
from fastapi import APIRouter, File, UploadFile, Form, HTTPException, BackgroundTasks, Depends, Query
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
from sqlalchemy import or_
from sqlalchemy.orm import Session, selectinload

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


# One video at a time avoids competing CPU inference jobs in this API worker.
_video_worker = anyio.CapacityLimiter(1)
_video_jobs = {}
_video_jobs_lock = Lock()


def _update_video_job(job_id: str, **fields):
    with _video_jobs_lock:
        _video_jobs[job_id].update(fields)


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
            'checkpoint_available': bool(model.get('weights') and (config.project_root / model['weights']).is_file()),
            'training_status': model.get('training_status', 'unverified'),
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
def detect_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    model_id: Optional[str] = Form(None),
    conf_thres: float = Form(0.25),
    iou_thres: float = Form(0.45),
    max_det: int = Form(300),
    sample_rate: int = Form(1, ge=1),  # Process every Nth frame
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

    try:
        with video_path.open("wb") as destination:
            shutil.copyfileobj(file.file, destination)
    except OSError:
        video_path.unlink(missing_ok=True)
        raise

    with _video_jobs_lock:
        finished = [
            key for key, state in _video_jobs.items()
            if state["status"] in ("completed", "failed")
        ]
        for key in finished[:-100]:
            del _video_jobs[key]
        _video_jobs[job_id] = {
            "status": "queued",
            "model_id": model_id,
            "decoded_frames": 0,
            "processed_frames": 0,
            "total_frames": None,
            "error": None,
            "source_path": str(video_path),
            "sample_rate": sample_rate,
            "drone_detections": 0,
            "frames_with_drones": 0,
            "annotated_ready": False,
        }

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
    await anyio.to_thread.run_sync(
        _process_video_job, job_id, video_path, model_id, conf_thres,
        iou_thres, max_det, sample_rate, limiter=_video_worker,
    )


def _write_video_timing(video_path: str, timing_path: Path):
    """Map raw frame indexes back to the source presentation timestamps."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise RuntimeError("FFprobe must be on PATH to preserve source video timestamps")
    probe = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=time_base,duration_ts:frame=best_effort_timestamp,duration,pkt_duration",
         "-of", "json", video_path],
        capture_output=True, text=True, check=True, timeout=120,
    )
    metadata = json.loads(probe.stdout)
    frames = metadata.get("frames", [])
    if not frames:
        raise ValueError("FFprobe found no decodable video frames")
    stream = metadata["streams"][0]
    time_base = stream["time_base"]
    origin = frames[0]["best_effort_timestamp"]
    with timing_path.open("w", encoding="ascii") as mapping:
        for index, frame in enumerate(frames):
            mapping.write(f"{index} {frame['best_effort_timestamp'] - origin} {time_base}\n")
    final_duration = stream.get("duration_ts", 0) - (frames[-1]["best_effort_timestamp"] - origin)
    if final_duration <= 0:
        final_duration = frames[-1].get("duration") or frames[-1].get("pkt_duration")
    return len(frames), time_base, final_duration


def _draw_video_boxes(frame, detections):
    height, width = frame.shape[:2]
    for det in detections:
        x1, x2 = (max(0, min(width - 1, round(x))) for x in (det.x_min, det.x_max))
        y1, y2 = (max(0, min(height - 1, round(y))) for y in (det.y_min, det.y_max))
        color = (38, 190, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"{det.class_name} {det.confidence:.2f}", (x1, max(18, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)


def _process_video_job(
    job_id: str,
    video_path: str,
    model_id: str,
    conf_thres: float,
    iou_thres: float,
    max_det: int,
    sample_rate: int,
):
    """Decode, infer, and commit video frames outside the API event loop."""
    cap = None
    encoder = None
    output = Path(video_path).with_suffix(".annotated.mp4")
    pending = output.with_suffix(".partial.mp4")
    timing_path = output.with_suffix(".timing.txt")
    _update_video_job(job_id, status="running")
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError("Could not open or decode the uploaded video")

        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        _update_video_job(job_id, total_frames=frame_count if frame_count > 0 else None)
        detector = get_detector(model_id)
        model_type = _get_model_type(model_id)
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("The source video has no usable frame rate")
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("FFmpeg must be on PATH to create an annotated MP4")
        probe_frames, time_base, final_duration = _write_video_timing(video_path, timing_path)
        _update_video_job(job_id, total_frames=probe_frames, reported_frames=frame_count or None)
        frame_idx = 0
        drone_detections = 0
        frames_with_drones = 0
        last_preview = 0
        processed_count = 0
        db_manager = get_db_manager()

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if encoder is None:
                height, width = frame.shape[:2]
                duration_options = []
                if final_duration and final_duration > 0:
                    duration_options = [
                        "-bsf:v", f"setts=duration='if(eq(N,{probe_frames - 1}),{final_duration},DURATION)'",
                    ]
                encoder = subprocess.Popen(
                    [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                     "-f", "rawvideo", "-pixel_format", "bgr24", "-video_size", f"{width}x{height}",
                     "-framerate", str(fps), "-i", "pipe:0", "-i", str(Path(video_path).resolve()),
                     "-map", "0:v:0", "-map", "1:a:0?", "-map_metadata", "-1",
                     "-c:v", "libx264", "-threads", "2", "-preset", "fast", "-bf", "0",
                     "-vf", f"fsync=file={timing_path.name},pad=ceil(iw/2)*2:ceil(ih/2)*2",
                     "-fps_mode", "passthrough", "-enc_time_base", time_base,
                     "-pix_fmt", "yuv420p", *duration_options,
                     "-c:a", "aac", "-movflags", "+faststart", str(pending.resolve())],
                    stdin=subprocess.PIPE, cwd=timing_path.parent,
                )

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
                        model_type=model_type,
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

                drone_count = sum(det.class_name.casefold() == "drone" for det in result.detections)
                drone_detections += drone_count
                frames_with_drones += bool(drone_count)
                _draw_video_boxes(frame, result.detections)
                if time.monotonic() - last_preview >= 0.75:
                    ok, jpeg = cv2.imencode(".jpg", frame)
                    if ok:
                        with _video_jobs_lock:
                            _video_jobs[job_id]["preview_jpeg"] = jpeg.tobytes()
                        last_preview = time.monotonic()
                processed_count += 1

            encoder.stdin.write(frame.tobytes())
            frame_idx += 1
            _update_video_job(
                job_id, decoded_frames=frame_idx, processed_frames=processed_count,
                drone_detections=drone_detections, frames_with_drones=frames_with_drones,
            )

        if not frame_idx:
            raise ValueError("No decodable frames in the uploaded video")
        if frame_idx != probe_frames:
            raise ValueError(f"Decoder returned {frame_idx} frames but timing metadata has {probe_frames}.")
        if frame_count > 0 and frame_idx < frame_count:
            _update_video_job(job_id, warning=f"Decoder returned {frame_idx} of {frame_count} reported frames. The source frame count may be inaccurate or the video may be truncated.")
        encoder.stdin.close()
        if encoder.wait(timeout=60) != 0:
            raise RuntimeError("FFmpeg failed to encode the annotated video")
        pending.replace(output)
        _update_video_job(job_id, status="completed", annotated_ready=True)
        logger.info(f"Video job {job_id} completed: {processed_count} frames processed")

    except Exception as exc:
        logger.exception("Video processing failed for job %s", job_id)
        _update_video_job(job_id, status="failed", error=str(exc))
    finally:
        if cap is not None:
            cap.release()
        if encoder is not None:
            if encoder.poll() is None:
                encoder.kill()
                encoder.wait()
            with suppress(BrokenPipeError):
                encoder.stdin.close()
        pending.unlink(missing_ok=True)
        timing_path.unlink(missing_ok=True)
        with _video_jobs_lock:
            _video_jobs[job_id].pop("preview_jpeg", None)


@router.get("/video/{job_id}/annotated")
def get_annotated_video(job_id: uuid.UUID):
    path = Path("data/temp") / f"{job_id}.annotated.mp4"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Annotated video is unavailable")
    return FileResponse(path, media_type="video/mp4", filename=f"{job_id}-annotated.mp4")


@router.get("/video/{job_id}/preview")
def get_video_preview(job_id: uuid.UUID):
    with _video_jobs_lock:
        jpeg = _video_jobs.get(str(job_id), {}).get("preview_jpeg")
    if jpeg is None:
        raise HTTPException(status_code=404, detail="Annotated preview is unavailable")
    return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.get("/results/{result_key}")
def get_detection_results(result_key: str, include_results: bool = True, job_id: Optional[str] = None):
    """Return recent detections or the latest records for a tracked video."""
    job_id = (job_id or "latest") if result_key == "latest" else result_key
    with _video_jobs_lock:
        job = _video_jobs.get(job_id, {}).copy()
    job.pop("preview_jpeg", None)
    source_path = job.pop("source_path", None)
    if not include_results:
        if not job:
            raise HTTPException(status_code=404, detail="Video job status is unavailable")
        return {"job_id": job_id, **job}
    db_manager = get_db_manager()
    session = db_manager.get_session_sync()
    try:
        query = session.query(Detection).options(selectinload(Detection.bounding_boxes))
        query = query.filter(Detection.num_detections > 0)
        if source_path:
            query = query.filter(Detection.source_path == source_path)
        elif job_id != "latest":
            try:
                safe_id = str(uuid.UUID(job_id))
            except ValueError:
                raise HTTPException(status_code=404, detail="Unknown detection job")
            query = query.filter(Detection.media_type == MediaType.VIDEO, or_(
                Detection.source_path.like(f"%/{safe_id}.%"),
                Detection.source_path.like(f"%\\{safe_id}.%"),
            ))
        detections = query.order_by(Detection.timestamp.desc()).limit(50).all()

        results = []
        for det in detections:
            bboxes = det.bounding_boxes
            results.append({
                "id": det.id,
                "timestamp": det.timestamp.isoformat(),
                "media_type": det.media_type,
                "model_id": det.model_id,
                "frame_number": det.frame_number,
                "job_id": Path(det.source_path).stem if det.media_type == MediaType.VIDEO and det.source_path else None,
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

        return {"job_id": job_id, **job, "results": results}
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