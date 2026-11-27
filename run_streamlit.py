#!/usr/bin/env python3
"""
Run Streamlit dashboard for Anti-Drone Detection System.
"""
import sys
import subprocess
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.utils.config import get_config


def main():
    config = get_config()
    dashboard_config = config.load_config("main.yaml").get('dashboard', {})

    streamlit_path = project_root / "src" / "streamlit_app" / "main.py"

    subprocess.run([
        sys.executable, "-m", "streamlit", "run", str(streamlit_path),
        "--server.port", str(dashboard_config.get('port', 8501)),
        "--server.address", dashboard_config.get('host', '0.0.0.0'),
        "--server.headless", "true",
        "--client.showSidebarNavigation", "false",
    ], cwd=project_root)


if __name__ == "__main__":
    main()
