"""
Logging configuration for the Anti-Drone Detection System.
"""
import logging
import logging.handlers
import sys
from pathlib import Path
from typing import Optional

from src.utils.config import get_config


def setup_logging(
    name: Optional[str] = None,
    level: Optional[str] = None,
    log_file: Optional[Path] = None,
    console: bool = True
) -> logging.Logger:
    """
    Set up logging configuration.

    Args:
        name: Logger name (defaults to root logger)
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Path to log file
        console: Whether to log to console

    Returns:
        Configured logger instance
    """
    config = get_config()

    # Use config defaults if not provided
    if level is None:
        level = config.get('logging.level', 'INFO')
    if log_file is None:
        log_file = Path(config.get('logging.file', 'logs/drone_detection.log'))
        if not log_file.is_absolute():
            log_file = config.project_root / log_file
    if console is None:
        console = config.get('logging.console', True)

    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper()))

    # Clear existing handlers
    logger.handlers.clear()

    # Format
    formatter = logging.Formatter(
        config.get('logging.format', '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    )

    # File handler with rotation
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.handlers.RotatingFileHandler(
            log_file,
            maxBytes=config.get('logging.max_bytes', 10485760),
            backupCount=config.get('logging.backup_count', 5),
            encoding='utf-8'
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    # Console handler
    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    return logger


def get_logger(name: str) -> logging.Logger:
    """Get a logger instance for a module."""
    return logging.getLogger(name)


# Initialize root logger on import
_root_logger = setup_logging()