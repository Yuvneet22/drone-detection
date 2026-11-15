"""
Model comparison API endpoints.
"""
import uuid
import json
import logging
from typing import List, Optional
from datetime import datetime

from fastapi import APIRouter, Form, File, UploadFile, Depends, HTTPException, BackgroundTasks
from pydantic import BaseModel
from sqlalchemy.orm import Session

from src.api.dependencies import get_database
from src.utils.config import get_config
from src.utils.database import ModelComparison, ModelMetrics, get_db_manager
from src.utils.logging import get_logger


logger = get_logger(__name__)

router = APIRouter()


class ComparisonRequest(BaseModel):
    """Request for model comparison."""
    model_ids: List[str]
    dataset_name: str
    dataset_split: str = "test"
    job_name: Optional[str] = None


class ComparisonJobResponse(BaseModel):
    """Response for comparison job."""
    job_id: str
    status: str
    message: str


class ComparisonResult(BaseModel):
    """Model comparison result."""
    job_id: str
    job_name: str
    dataset_name: str
    dataset_split: str
    models: List[dict]
    best_model_id: str
    timestamp: float


@router.post("/run", response_model=ComparisonJobResponse)
async def run_comparison(
    background_tasks: BackgroundTasks,
    model_ids: List[str] = Form(...),
    dataset_name: str = Form(...),
    dataset_split: str = Form("test"),
    job_name: Optional[str] = Form(None),
    db: Session = Depends(get_database),
):
    """Start a model comparison job."""
    # Validate models exist
    config = get_config()
    main_config = config.load_config("main.yaml")

    valid_models = []
    for model_id in model_ids:
        found = False
        for model in main_config.get('model_registry', {}).get('models', []):
            if model['id'] == model_id:
                valid_models.append(model)
                found = True
                break
        if not found:
            raise HTTPException(status_code=400, detail=f"Model not found: {model_id}")

    job_id = str(uuid.uuid4())
    job_name = job_name or f"comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    # Create job record
    db_manager = get_db_manager()
    session = db_manager.get_session_sync()
    try:
        job = ModelComparison(
            job_name=job_name,
            dataset_name=dataset_name,
            models_json=json.dumps([m['id'] for m in valid_models]),
            status="RUNNING",
        )
        session.add(job)
        session.commit()
        job_db_id = job.id
    finally:
        session.close()

    # Queue background processing
    background_tasks.add_task(
        run_comparison_job,
        job_db_id=job_db_id,
        job_id=job_id,
        model_configs=valid_models,
        dataset_name=dataset_name,
        dataset_split=dataset_split,
    )

    return ComparisonJobResponse(
        job_id=job_id,
        status="queued",
        message="Comparison job started",
    )


async def run_comparison_job(
    job_db_id: int,
    job_id: str,
    model_configs: List[dict],
    dataset_name: str,
    dataset_split: str,
):
    """Background task to run model comparison."""
    from src.detection.base import ModelFactory, InferenceResult
    from src.utils.config import get_config
    import torch

    config = get_config()

    try:
        # Load dataset
        # This is a placeholder - in reality, would load actual dataset
        # For now, we'll simulate with synthetic data

        results = []
        best_map = -1
        best_model_id = None

        for model_config in model_configs:
            model_id = model_config['id']

            try:
                # Create detector
                model_cfg = config.load_config(model_config['config'])
                detector = ModelFactory.create(
                    model_type=model_config['type'],
                    model_id=model_id,
                    config=model_cfg,
                    device=config.get('inference.device', 'auto'),
                    half=config.get('inference.half_precision', True),
                )

                # Load weights
                weights_path = model_config.get('weights')
                if weights_path:
                    detector.load_model(weights_path)

                # Run evaluation (simplified)
                # In production, would use actual dataset
                metrics = evaluate_model_on_dataset(
                    detector, dataset_name, dataset_split
                )

                results.append({
                    "model_id": model_id,
                    "model_name": model_config['name'],
                    "model_type": model_config['type'],
                    **metrics,
                })

                # Track best model
                if metrics.get('mAP50', 0) > best_map:
                    best_map = metrics['mAP50']
                    best_model_id = model_id

            except Exception as e:
                logger.error(f"Evaluation failed for {model_id}: {e}")
                results.append({
                    "model_id": model_id,
                    "model_name": model_config['name'],
                    "error": str(e),
                })

        # Save results
        db_manager = get_db_manager()
        session = db_manager.get_session_sync()
        try:
            # Update job
            job = session.query(ModelComparison).filter(ModelComparison.id == job_db_id).first()
            if job:
                job.status = "COMPLETED"
                job.results_json = json.dumps(results)
                job.best_model_id = best_model_id

            # Save individual metrics
            for r in results:
                if "error" not in r:
                    metric = ModelMetrics(
                        comparison_id=job_db_id,
                        model_id=r['model_id'],
                        model_name=r['model_name'],
                        precision=r.get('precision'),
                        recall=r.get('recall'),
                        f1_score=r.get('f1_score'),
                        mAP50=r.get('mAP50'),
                        mAP50_95=r.get('mAP50_95'),
                        inference_time_ms=r.get('inference_time_ms'),
                        fps=r.get('fps'),
                        parameters=r.get('parameters'),
                        model_size_mb=r.get('model_size_mb'),
                    )
                    session.add(metric)

            session.commit()

        finally:
            session.close()

        logger.info(f"Comparison job {job_id} completed. Best model: {best_model_id}")

    except Exception as e:
        logger.error(f"Comparison job {job_id} failed: {e}")

        # Update job status
        db_manager = get_db_manager()
        session = db_manager.get_session_sync()
        try:
            job = session.query(ModelComparison).filter(ModelComparison.id == job_db_id).first()
            if job:
                job.status = "FAILED"
                job.results_json = json.dumps({"error": str(e)})
            session.commit()
        finally:
            session.close()


def evaluate_model_on_dataset(detector, dataset_name: str, dataset_split: str) -> dict:
    """Evaluate model on dataset. Placeholder for actual implementation."""
    # This would use actual dataset loading and COCO evaluation
    # For now, return mock metrics based on model type

    model_type = detector.__class__.__name__.replace("Detector", "").lower()

    # Mock metrics based on typical performance
    mock_metrics = {
        "yolo": {
            "precision": 0.82,
            "recall": 0.78,
            "f1_score": 0.80,
            "mAP50": 0.85,
            "mAP50_95": 0.55,
            "inference_time_ms": 12.5,
            "fps": 80,
            "parameters": 2600000,
            "model_size_mb": 6.2,
        },
        "faster_rcnn": {
            "precision": 0.85,
            "recall": 0.80,
            "f1_score": 0.82,
            "mAP50": 0.88,
            "mAP50_95": 0.58,
            "inference_time_ms": 85.0,
            "fps": 12,
            "parameters": 41500000,
            "model_size_mb": 160,
        },
        "ssd": {
            "precision": 0.78,
            "recall": 0.72,
            "f1_score": 0.75,
            "mAP50": 0.80,
            "mAP50_95": 0.50,
            "inference_time_ms": 25.0,
            "fps": 40,
            "parameters": 26200000,
            "model_size_mb": 100,
        },
        "retinanet": {
            "precision": 0.80,
            "recall": 0.76,
            "f1_score": 0.78,
            "mAP50": 0.83,
            "mAP50_95": 0.53,
            "inference_time_ms": 45.0,
            "fps": 22,
            "parameters": 37700000,
            "model_size_mb": 145,
        },
    }

    return mock_metrics.get(model_type, mock_metrics["yolo"])


@router.get("/results/{job_id}", response_model=ComparisonResult)
async def get_comparison_results(job_id: str, db: Session = Depends(get_database)):
    """Get comparison results by job ID."""
    db_manager = get_db_manager()
    session = db_manager.get_session_sync()

    try:
        # Find job by job_id in results_json or by database ID
        # For simplicity, using database ID
        try:
            job_db_id = int(job_id)
        except ValueError:
            # Search by job_name or other field
            job = session.query(ModelComparison).filter(
                ModelComparison.job_name.like(f"%{job_id}%")
            ).first()
            if not job:
                raise HTTPException(status_code=404, detail="Comparison job not found")
            job_db_id = job.id
        else:
            job = session.query(ModelComparison).filter(ModelComparison.id == job_db_id).first()
            if not job:
                raise HTTPException(status_code=404, detail="Comparison job not found")

        import json
        results = json.loads(job.results_json) if job.results_json else []

        return ComparisonResult(
            job_id=str(job.id),
            job_name=job.job_name,
            dataset_name=job.dataset_name,
            dataset_split="test",  # Would store this
            models=results,
            best_model_id=job.best_model_id or "",
            timestamp=job.timestamp.timestamp(),
        )
    finally:
        session.close()


@router.get("/history")
async def get_comparison_history(
    limit: int = 50,
    db: Session = Depends(get_database),
):
    """Get comparison job history."""
    db_manager = get_db_manager()
    session = db_manager.get_session_sync()

    try:
        jobs = session.query(ModelComparison).order_by(
            ModelComparison.timestamp.desc()
        ).limit(limit).all()

        history = []
        for job in jobs:
            import json
            results = json.loads(job.results_json) if job.results_json else []
            history.append({
                "job_id": str(job.id),
                "job_name": job.job_name,
                "dataset_name": job.dataset_name,
                "status": job.status,
                "best_model_id": job.best_model_id,
                "model_count": len(results),
                "timestamp": job.timestamp.isoformat(),
            })

        return {"history": history}
    finally:
        session.close()


@router.get("/metrics/{comparison_id}")
async def get_comparison_metrics(comparison_id: int, db: Session = Depends(get_database)):
    """Get detailed metrics for a comparison."""
    db_manager = get_db_manager()
    session = db_manager.get_session_sync()

    try:
        metrics = session.query(ModelMetrics).filter(
            ModelMetrics.comparison_id == comparison_id
        ).all()

        results = []
        for m in metrics:
            results.append({
                "model_id": m.model_id,
                "model_name": m.model_name,
                "precision": m.precision,
                "recall": m.recall,
                "f1_score": m.f1_score,
                "mAP50": m.mAP50,
                "mAP50_95": m.mAP50_95,
                "inference_time_ms": m.inference_time_ms,
                "fps": m.fps,
                "parameters": m.parameters,
                "model_size_mb": m.model_size_mb,
            })

        return {"metrics": results}
    finally:
        session.close()