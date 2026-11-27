"""
Model management API endpoints.
"""
from typing import Optional, List

from fastapi import APIRouter, Query, Depends, HTTPException, Form, File, UploadFile
from pydantic import BaseModel
from sqlalchemy.orm import Session

from src.api.dependencies import get_database
from src.utils.config import get_config
from src.detection.base import ModelFactory
from src.utils.logging import get_logger


logger = get_logger(__name__)

router = APIRouter()


class ModelInfo(BaseModel):
    """Model information."""
    id: str
    name: str
    type: str
    description: str
    params_m: Optional[float] = None
    flops_b: Optional[float] = None
    weights_path: Optional[str] = None
    checkpoint_available: bool = False
    training_status: str = 'unverified'


class ModelDetail(BaseModel):
    """Detailed model information."""
    id: str
    name: str
    type: str
    description: str
    config: dict
    weights_path: Optional[str] = None


@router.get("", response_model=List[ModelInfo])
async def list_models():
    """List all registered models."""
    config = get_config()
    main_config = config.load_config("main.yaml")

    models = []
    for model in main_config.get('model_registry', {}).get('models', []):
        models.append(ModelInfo(
            id=model['id'],
            name=model['name'],
            type=model['type'],
            description=model['description'],
            params_m=model.get('params_m'),
            flops_b=model.get('flops_b'),
            weights_path=model.get('weights'),
            checkpoint_available=bool(model.get('weights') and (config.project_root / model['weights']).is_file()),
            training_status=model.get('training_status', 'unverified'),
        ))

    return models


@router.get("/{model_id}", response_model=ModelDetail)
async def get_model(model_id: str):
    """Get detailed model information."""
    config = get_config()
    main_config = config.load_config("main.yaml")

    model_info = None
    for model in main_config.get('model_registry', {}).get('models', []):
        if model['id'] == model_id:
            model_info = model
            break

    if not model_info:
        raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")

    # Load model-specific config
    model_config = config.load_config(model_info['config'])

    return ModelDetail(
        id=model_info['id'],
        name=model_info['name'],
        type=model_info['type'],
        description=model_info['description'],
        config=model_config,
        weights_path=model_info.get('weights'),
    )


@router.get("/types/available")
async def get_available_model_types():
    """Get available model types."""
    return {
        "types": ModelFactory.get_available_types(),
    }


@router.post("/compare/benchmark")
async def compare_models_benchmark(
    model_ids: List[str] = Form(...),
    num_runs: int = Form(50),
    input_size: str = Form("640,640"),
):
    """Benchmark multiple models for comparison."""
    config = get_config()
    main_config = config.load_config("main.yaml")

    w, h = map(int, input_size.split(","))
    results = []

    for model_id in model_ids:
        # Find model info
        model_info = None
        for model in main_config.get('model_registry', {}).get('models', []):
            if model['id'] == model_id:
                model_info = model
                break

        if not model_info:
            results.append({
                "model_id": model_id,
                "error": "Model not found",
            })
            continue

        try:
            model_config = config.load_config(model_info['config'])
            detector = ModelFactory.create(
                model_type=model_info['type'],
                model_id=model_id,
                config=model_config,
                device=config.get('inference.device', 'auto'),
                half=config.get('inference.half_precision', True),
            )

            weights_path = model_info.get('weights')
            if weights_path:
                detector.load_model(weights_path)

            benchmark = detector.benchmark(
                num_runs=num_runs,
                input_size=(w, h),
            )

            results.append({
                "model_id": model_id,
                "model_name": model_info['name'],
                "model_type": model_info['type'],
                "benchmark": benchmark,
            })

        except Exception as e:
            logger.error(f"Benchmark failed for {model_id}: {e}")
            results.append({
                "model_id": model_id,
                "model_name": model_info['name'],
                "error": str(e),
            })

    return {
        "input_size": [w, h],
        "num_runs": num_runs,
        "results": results,
    }


@router.post("/{model_id}/benchmark")
async def benchmark_model(
    model_id: str,
    num_runs: int = Form(100),
    input_size: str = Form("640,640"),
):
    """Benchmark a specific model."""
    from src.detection.base import ModelFactory
    from src.utils.config import get_config

    config = get_config()

    # Validate model exists
    main_config = config.load_config("main.yaml")
    model_info = None
    for model in main_config.get('model_registry', {}).get('models', []):
        if model['id'] == model_id:
            model_info = model
            break

    if not model_info:
        raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")

    # Create detector
    model_config = config.load_config(model_info['config'])
    detector = ModelFactory.create(
        model_type=model_info['type'],
        model_id=model_id,
        config=model_config,
        device=config.get('inference.device', 'auto'),
        half=config.get('inference.half_precision', True),
    )

    # Load weights if available
    weights_path = model_info.get('weights')
    if weights_path:
        try:
            detector.load_model(weights_path)
        except Exception as e:
            logger.warning(f"Could not load weights for {model_id}: {e}")

    # Run benchmark
    w, h = map(int, input_size.split(","))
    result = detector.benchmark(
        num_runs=num_runs,
        input_size=(w, h),
    )

    return {
        "model_id": model_id,
        "model_name": model_info['name'],
        "input_size": [w, h],
        "num_runs": num_runs,
        "benchmark": result,
    }
