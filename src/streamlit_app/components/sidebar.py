"""
Sidebar component for Streamlit dashboard.
"""
import streamlit as st
import requests
from typing import Dict, Any, List
from src.utils.config import get_config


API_BASE_URL = "http://127.0.0.1:8000/api/v1"


def render_sidebar() -> str:
    """Render sidebar and return selected page."""

    with st.sidebar:
        st.markdown("## 🛸 Anti-Drone System")
        st.markdown("---")

        # System status
        render_system_status()

        st.markdown("---")

        # Navigation
        pages = [
            "📊 Dashboard",
            "🎯 Detection",
            "📈 Model Comparison",
            "🌡️ Environmental",
            "⚠️ Risk Assessment",
            "⚡ Performance",
        ]

        selected = st.radio(
            "Navigation",
            pages,
            label_visibility="collapsed",
        )

        st.markdown("---")

        # Model selection
        render_model_selector()

        st.markdown("---")

        # Settings
        render_settings()

    return selected


def render_system_status():
    """Render system status indicators."""
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=2)
        if response.status_code == 200:
            st.success("🟢 API Connected")
        else:
            st.error("🔴 API Error")
    except:
        st.error("🔴 API Disconnected")

    # Sensor status
    try:
        response = requests.get(f"{API_BASE_URL}/environmental/status", timeout=2)
        if response.status_code == 200:
            status = response.json()
            cols = st.columns(3)
            sensors = ['bme280', 'mpu6050', 'anemometer']
            for i, sensor in enumerate(sensors):
                with cols[i]:
                    sensor_status = status.get(sensor, {})
                    if sensor_status.get('available', False):
                        st.markdown(f"✅ {sensor.upper()}")
                    else:
                        st.markdown(f"❌ {sensor.upper()}")
    except:
        st.caption("Sensor status unavailable")


def render_model_selector():
    """Render model selection dropdown."""
    st.markdown("### 🤖 Active Model")

    try:
        response = requests.get(f"{API_BASE_URL}/detect/models", timeout=2)
        if response.status_code == 200:
            data = response.json()
            models = data.get('models', [])
            active_model = data.get('active_model', 'yolo11n')

            model_options = {m['id']: f"{m['name']} ({m['type']})" for m in models}

            selected = st.selectbox(
                "Select Model",
                options=list(model_options.keys()),
                format_func=lambda x: model_options[x],
                index=list(model_options.keys()).index(active_model) if active_model in model_options else 0,
            )

            if selected != active_model:
                if st.button("Switch Model"):
                    switch_response = requests.post(
                        f"{API_BASE_URL}/detect/models/{selected}/select",
                        timeout=10,
                    )
                    if switch_response.status_code == 200:
                        st.success(f"Switched to {model_options[selected]}")
                        st.rerun()
                    else:
                        st.error("Failed to switch model")
        else:
            st.caption("Models unavailable")
    except:
        st.caption("Model service unavailable")


def render_settings():
    """Render settings panel."""
    st.markdown("### ⚙️ Settings")

    # Detection settings
    with st.expander("Detection Settings"):
        conf_thres = st.slider(
            "Confidence Threshold",
            0.0, 1.0, 0.25, 0.05,
            key="conf_thres"
        )
        iou_thres = st.slider(
            "IoU Threshold",
            0.0, 1.0, 0.45, 0.05,
            key="iou_thres"
        )
        max_det = st.number_input(
            "Max Detections",
            1, 1000, 300,
            key="max_det"
        )

    # Environmental settings
    with st.expander("Environmental"):
        update_interval = st.slider(
            "Update Interval (s)",
            1, 60, 5,
            key="env_interval"
        )
        st.caption(f"Risk weights: T:0.20, P:0.15, H:0.15, W:0.25, V:0.25")

    # Store settings in session state
    st.session_state.detection_config = {
        'conf_thres': conf_thres,
        'iou_thres': iou_thres,
        'max_det': max_det,
    }
    st.session_state.env_config = {
        'update_interval': update_interval,
    }


def api_request(method: str, endpoint: str, **kwargs) -> Dict[str, Any]:
    """Make API request with error handling."""
    url = f"{API_BASE_URL}{endpoint}"
    try:
        response = requests.request(method, url, timeout=10, **kwargs)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"API Error: {str(e)}")
        return {}


def get_detection_config() -> Dict[str, Any]:
    """Get current detection config from session state."""
    return st.session_state.get('detection_config', {
        'conf_thres': 0.25,
        'iou_thres': 0.45,
        'max_det': 300,
    })


def get_env_config() -> Dict[str, Any]:
    """Get current environmental config from session state."""
    return st.session_state.get('env_config', {
        'update_interval': 5,
    })