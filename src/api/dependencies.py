"""
FastAPI dependencies for the Anti-Drone Detection System.
"""
from typing import Generator, Optional
from fastapi import Depends, HTTPException, Header, status
from sqlalchemy.orm import Session

from src.utils.database import get_db_manager
from src.utils.config import get_config
from src.utils.logging import get_logger


logger = get_logger(__name__)


def get_database() -> Generator[Session, None, None]:
    """Get database session."""
    db_manager = get_db_manager()
    session = db_manager.get_session_sync()
    try:
        yield session
    finally:
        session.close()


async def get_current_model(model_id: Optional[str] = Header(None, alias="X-Model-ID")) -> str:
    """Get current model ID from header or default."""
    config = get_config()
    return model_id or config.get('default_model', 'yolo11n')


# API Key authentication (optional)
async def verify_api_key(
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
    authorization: Optional[str] = Header(None),
) -> Optional[str]:
    """Verify API key or JWT token."""
    config = get_config()

    # Check if auth is enabled
    if not config.get('api.auth.enabled', False):
        return None

    # Check API key
    valid_keys = config.get('api.auth.api_keys', [])
    if x_api_key and x_api_key in valid_keys:
        return x_api_key

    # Check JWT Bearer token
    if authorization and authorization.startswith("Bearer "):
        token = authorization[7:]
        # In production, validate JWT token
        # For now, accept any token if configured
        if config.get('api.auth.accept_any_token', False):
            return token

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or missing authentication",
        headers={"WWW-Authenticate": "Bearer"},
    )


# Rate limiting dependency (simple in-memory)
_request_counts = {}
_request_lock = None


async def rate_limit(
    request_ip: str = Header(None, alias="X-Forwarded-For"),
) -> None:
    """Simple rate limiting."""
    import time
    import threading

    global _request_lock
    if _request_lock is None:
        _request_lock = threading.Lock()

    config = get_config()
    limit = config.get('api.rate_limit', 100)  # requests per minute
    window = 60  # seconds

    ip = request_ip or "unknown"
    current_time = time.time()

    with _request_lock:
        if ip not in _request_counts:
            _request_counts[ip] = []

        # Clean old requests
        _request_counts[ip] = [
            t for t in _request_counts[ip] if current_time - t < window
        ]

        if len(_request_counts[ip]) >= limit:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded",
            )

        _request_counts[ip].append(current_time)


# Pagination dependency
class PaginationParams:
    def __init__(
        self,
        page: int = 1,
        page_size: int = 20,
        max_page_size: int = 100,
    ):
        self.page = max(1, page)
        self.page_size = min(max(1, page_size), max_page_size)
        self.offset = (self.page - 1) * self.page_size
        self.limit = self.page_size


def get_pagination(
    page: int = 1,
    page_size: int = 20,
) -> PaginationParams:
    return PaginationParams(page, page_size)