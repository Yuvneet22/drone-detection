"""
FastAPI Application for Anti-Drone Detection System
Main entry point for the REST API server.
"""
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, Request, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.openapi.docs import get_swagger_ui_html, get_redoc_html

from src.api.routes import detection, models, environmental, risk, comparison, health, image_assessment
from src.api.dependencies import get_database
from src.utils.config import get_config
from src.utils.logging import get_logger, setup_logging
from src.utils.database import init_database


logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan manager."""
    # Startup
    logger.info("Starting Anti-Drone Detection System API")

    # Initialize database
    init_database()
    logger.info("Database initialized")

    # Initialize sensor manager
    from src.environmental.sensors.sensor_manager import init_sensor_manager
    sensor_manager = init_sensor_manager()
    sensor_manager.start_monitoring(interval=2.0)
    logger.info("Environmental monitoring started")

    yield

    # Shutdown
    logger.info("Shutting down Anti-Drone Detection System API")
    sensor_manager.stop_monitoring()
    logger.info("Environmental monitoring stopped")


def create_app() -> FastAPI:
    """Create and configure FastAPI application."""
    config = get_config()

    # Setup logging
    setup_logging()

    app = FastAPI(
        title="Anti-Drone Detection System API",
        description="REST API for environment-aware drone detection and identification",
        version="1.0.0",
        docs_url=None,  # Custom docs endpoints
        redoc_url=None,
        lifespan=lifespan,
    )

    # CORS middleware
    cors_config = config.get('api.cors', {})
    if cors_config.get('enabled', True):
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cors_config.get('allow_origins', ["*"]),
            allow_credentials=True,
            allow_methods=cors_config.get('allow_methods', ["*"]),
            allow_headers=cors_config.get('allow_headers', ["*"]),
        )

    # Include routers
    app.include_router(health.router, prefix="/api/v1", tags=["Health"])
    app.include_router(detection.router, prefix="/api/v1/detect", tags=["Detection"])
    app.include_router(models.router, prefix="/api/v1/models", tags=["Models"])
    app.include_router(environmental.router, prefix="/api/v1/environmental", tags=["Environmental"])
    app.include_router(risk.router, prefix="/api/v1/risk", tags=["Risk Assessment"])
    app.include_router(image_assessment.router, prefix="/api/v1/image-assessment", tags=["Image Assessment"])
    app.include_router(comparison.router, prefix="/api/v1/comparison", tags=["Model Comparison"])

    # Custom docs endpoints
    @app.get("/docs", include_in_schema=False)
    async def custom_swagger_ui_html():
        return get_swagger_ui_html(
            openapi_url="/openapi.json",
            title="Anti-Drone Detection System API - Swagger UI",
        )

    @app.get("/redoc", include_in_schema=False)
    async def redoc_html():
        return get_redoc_html(
            openapi_url="/openapi.json",
            title="Anti-Drone Detection System API - ReDoc",
        )

    # Global exception handler
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        logger.error(f"Unhandled exception: {exc}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={
                "status": "error",
                "error": {
                    "code": "INTERNAL_SERVER_ERROR",
                    "message": "An unexpected error occurred",
                    "details": str(exc) if config.get('logging.level') == 'DEBUG' else None,
                }
            },
        )

    # Root endpoint
    @app.get("/", include_in_schema=False)
    async def root():
        return {
            "name": "Anti-Drone Detection System API",
            "version": "1.0.0",
            "description": "Environment-aware drone detection and identification system",
            "docs": "/docs",
            "redoc": "/redoc",
            "health": "/api/v1/health",
        }

    return app


# Create app instance
app = create_app()


if __name__ == "__main__":
    import uvicorn

    config = get_config()
    uvicorn.run(
        "src.api.main:app",
        host=config.get('api.host', '0.0.0.0'),
        port=config.get('api.port', 8000),
        reload=config.get('api.reload', True),
        workers=config.get('api.workers', 1),
        log_level=config.get('logging.level', 'info').lower(),
    )