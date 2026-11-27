
"""
Health check endpoints.
"""
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from sqlalchemy import text

from src.api.dependencies import get_database
from src.utils.config import get_config
from src.utils.database import get_db_manager
from src.environmental.sensors.sensor_manager import get_sensor_manager


router = APIRouter()


@router.get("/health")
async def health_check():
    """Basic health check endpoint."""
    return {
        "status": "healthy",
        "service": "anti-drone-detection-api",
        "version": "1.0.0",
    }


@router.get("/health/detailed")
async def detailed_health_check(db: Session = Depends(get_database)):
    """Detailed health check with component status."""
    config = get_config()
    db_manager = get_db_manager()
    sensor_manager = get_sensor_manager()

    # Check database
    db_status = "healthy"
    try:
        db.execute(text("SELECT 1"))
    except Exception as e:
        db_status = f"unhealthy: {str(e)}"

    # Check sensors
    sensor_status = sensor_manager.get_sensor_status()

    # Check models
    from src.detection.base import ModelFactory
    available_models = ModelFactory.get_available_types()

    return {
        "status": "healthy" if db_status == "healthy" else "degraded",
        "components": {
            "database": db_status,
            "sensors": sensor_status,
            "models": {
                "available_types": available_models,
                "registry_loaded": len(available_models) > 0,
            },
        },
        "config": {
            "api_host": config.get('api.host'),
            "api_port": config.get('api.port'),
            "log_level": config.get('logging.level'),
        },
    }


@router.get("/health/ready")
async def readiness_check(db: Session = Depends(get_database)):
    """Kubernetes readiness probe."""
    try:
        db.execute(text("SELECT 1"))
        return {"status": "ready"}
    except Exception:
        return {"status": "not ready"}, 503


@router.get("/health/live")
async def liveness_check():
    """Kubernetes liveness probe."""
    return {"status": "alive"}
