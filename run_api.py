#!/usr/bin/env python3
"""
Run FastAPI server for Anti-Drone Detection System.
"""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

import uvicorn
from src.utils.config import get_config


def main():
    config = get_config()

    uvicorn.run(
        "src.api.main:app",
        host=config.get('api.host', '0.0.0.0'),
        port=config.get('api.port', 8000),
        reload=config.get('api.reload', True),
        workers=config.get('api.workers', 1),
        log_level=config.get('logging.level', 'info').lower(),
    )


if __name__ == "__main__":
    main()