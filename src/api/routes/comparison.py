"""
Model comparison API endpoints.
"""
import asyncio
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
    status: str


def comparison_dataset(config, name, split):
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unsupported dataset split: {split}")
    if name == "dut_anti_uav":
        if split != "test":
            raise ValueError("DUT Anti-UAV is available only as the official test split")
        return config.get_path("results_root") / "chapter_5_drone_accuracy" / "dut_test" / "dataset"

    root = (config.get_path("data_root") / "datasets").resolve()
    dataset = (root / name).resolve()
    if dataset.parent != root:
        raise ValueError("Dataset must be a named directory in data/datasets")
    return dataset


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

    if not valid_models:
        raise HTTPException(status_code=400, detail="Choose at least one model")
    if dataset_name == "dut_anti_uav" and any(model["id"] != "drone_yolo11n" for model in valid_models):
        raise HTTPException(
            status_code=400,
            detail="Choose Drone YOLO11 Nano for DUT Anti-UAV. Use Quick Benchmark to compare speed.",
        )


    try:
        dataset = comparison_dataset(config, dataset_name, dataset_split)
        if not any(path.is_file() for path in (
            dataset / dataset_split / "annotations.json",
            dataset / "annotations" / f"{dataset_split}.json",
        )):
            raise ValueError(f"No labelled COCO annotations for {dataset_name} ({dataset_split}). "
                             "Choose DUT Anti-UAV for the prepared test split.")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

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
        job_id=str(job_db_id),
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
    from src.detection.evaluation import evaluate_checkpoint

    config = get_config()

    try:
        results = []
        best_map = -1
        best_model_id = None

        for model_config in model_configs:
            model_id = model_config['id']

            try:
                dataset = comparison_dataset(config, dataset_name, dataset_split)
                metrics = await asyncio.to_thread(
                    evaluate_checkpoint,
                    model_id, config.project_root / model_config["weights"], dataset, dataset_split,
                    device=config.get("inference.device", "auto"),
                )
                metrics.pop("predictions")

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
                job.status = comparison_status(results)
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

        logger.info("Comparison job %s finished with status %s", job_id, comparison_status(results))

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


def verified(row):
    return row.get("evaluation", {}).get("source") == "local_coco_v1"


def comparison_status(results):
    count = sum(verified(row) for row in results)
    if count:
        return "COMPLETED" if count == len(results) else "PARTIAL"
    return "FAILED" if results and all("error" in row for row in results) else "NOT_EVALUATED"


def read_results(job):
    payload = json.loads(job.results_json) if job.results_json else []
    if isinstance(payload, dict):
        return [{"error": payload.get("error", "Evaluation failed")}]
    return payload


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
        results = read_results(job)

        return ComparisonResult(
            job_id=str(job.id),
            job_name=job.job_name,
            dataset_name=job.dataset_name,
            dataset_split=next((r["evaluation"]["split"] for r in results if verified(r)), "unknown"),
            models=[r if verified(r) or "error" in r else {
                "model_id": r["model_id"], "model_name": r["model_name"],
                "error": "Not evaluated: historical result has no verified measurement",
            } for r in results],
            best_model_id=(job.best_model_id or "") if any(verified(r) for r in results) else "",
            status=comparison_status(results) if results else job.status,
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
            results = read_results(job)
            history.append({
                "job_id": str(job.id),
                "job_name": job.job_name,
                "dataset_name": job.dataset_name,
                "status": comparison_status(results) if results else job.status,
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
        job = session.get(ModelComparison, comparison_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Comparison job not found")
        return {"metrics": [row for row in read_results(job) if verified(row)]}
    finally:
        session.close()