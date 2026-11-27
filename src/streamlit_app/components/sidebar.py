
"""
Sidebar for the Anti-Drone Monitoring System.
"""

import streamlit as st
import requests
from typing import Dict, Any

from src.utils.config import get_config

NAV_ICONS = {
    "Dashboard": "home", "Detection": "center_focus_strong", "Model Comparison": "layers",
    "Environmental": "thermostat", "Risk Assessment": "shield", "Performance": "monitoring",
    "Settings": "settings",
}

API_BASE_URL = "http://127.0.0.1:8000/api/v1"


def render_sidebar() -> str:
    """Render the command-center sidebar."""

    with st.sidebar:
        st.markdown(
            """
            <p class="system-name">Anti-Drone Monitoring</p>
            <p class="system-subtitle">Surveillance control panel</p>
            """,
            unsafe_allow_html=True,
        )

        with st.container(key="operations_nav"):
            selected = st.radio(
                "Navigation",
                list(NAV_ICONS),
                format_func=lambda page: f":material/{NAV_ICONS[page]}: {page}",
                label_visibility="collapsed",
                key="command_navigation",
            )
        st.divider()
        render_system_status()
        st.divider()
        render_model_selector()

    return selected


def render_system_status():
    """Display API and environmental sensor status."""

    st.caption("SYSTEM STATUS")

    try:
        response = requests.get(
            f"{API_BASE_URL}/health", timeout=2
        )
        st.session_state.operations_api_status = "Connected" if response.ok else "Error"
        if response.ok:
            st.success("API connected")
        else:
            st.error("API error")
    except requests.exceptions.RequestException:
        st.session_state.operations_api_status = "Disconnected"
        st.error("API disconnected")

    try:
        response = requests.get(
            f"{API_BASE_URL}/environmental/status",
            timeout=2,
        )
        response.raise_for_status()
        status = response.json()

        sensor_labels = {
            "bme280": "BME280",
            "mpu6050": "MPU6050",
            "anemometer": "WIND",
        }

        for sensor_id, label in sensor_labels.items():
            sensor_status = status.get(sensor_id, {})
            available = (
                isinstance(sensor_status, dict)
                and sensor_status.get("available", False)
            )

            indicator = "🟢" if available else "⚪"
            source = sensor_status.get("type") if isinstance(sensor_status, dict) else None
            label_state = "Simulated" if available and source == "mock" else "Online" if available else "Offline"
            st.caption(f"{label}: {label_state}")

    except (requests.exceptions.RequestException, ValueError):
        st.caption("Sensor status unavailable")


def model_training_label(model):
    """Describe registry training metadata without inferring it from the name."""
    return {
        "verified_drone": "Verified drone-trained",
        "coco": "COCO / no drone class",
    }.get(model.get("training_status"), "Training unverified")


def render_model_selector():
    """Select an inference model from the backend registry."""

    st.caption("ACTIVE DETECTION MODEL")

    try:
        response = requests.get(
            f"{API_BASE_URL}/detect/models", timeout=3
        )
        response.raise_for_status()

        data = response.json()
        models = data.get("models", [])
        active_model = data.get("active_model") or get_config().get("default_model")

        if not models:
            st.caption("No models available")
            return

        short_names = {
            "drone_yolo11n": "Drone Nano", "yolo11n": "Nano", "yolo11s": "Small",
            "drone_yolo11s": "Small Alias", "yolo11m": "Medium",
        }
        status_labels = {"verified_drone": "Verified", "coco": "COCO"}
        model_options = {
            model["id"]: f"{short_names.get(model['id'], model['name'])} [{status_labels.get(model.get('training_status'), 'Unverified')}]"
            for model in models if model.get("checkpoint_available", True)
        }

        active = next((model for model in models if model["id"] == active_model), None)
        if active:
            st.text(active["name"])
            st.caption(model_training_label(active))
            description = {
                "verified_drone": "Detects drones with the verified Drone Nano checkpoint.",
                "coco": "General-purpose object detection.",
            }.get(active.get("training_status"), "Training status has not been verified.")
            st.caption(description)

        model_ids = list(model_options)
        if not model_ids:
            st.info("No local checkpoints available.")
            return

        selected = st.selectbox(
            "Detection model",
            options=model_ids,
            format_func=lambda model_id: model_options[model_id],
            index=(
                model_ids.index(active_model)
                if active_model in model_ids
                else 0
            ),
            key="command_model_selector",
        )

        if selected != active_model:
            if st.button(
                "Activate Model",
                width="stretch",
            ):
                with st.spinner("Loading model..."):
                    try:
                        switch_response = requests.post(
                            f"{API_BASE_URL}/detect/models/"
                            f"{selected}/select",
                            timeout=120,
                        )
                        switch_response.raise_for_status()
                        st.success("Model activated")
                        st.rerun()
                    except requests.exceptions.RequestException as exc:
                        st.error(f"Model switch failed: {exc}")

    except (requests.exceptions.RequestException, ValueError, KeyError):
        st.caption("Model service unavailable")


def render_settings():
    """Detection and environmental settings."""

    detection = get_detection_config()
    environment = get_env_config()

    with st.expander("Detection Parameters"):
        conf_thres = st.slider(
            "Confidence threshold",
            0.0,
            1.0,
            detection["conf_thres"],
            0.05,
            key="conf_thres",
        )

        iou_thres = st.slider(
            "IoU threshold",
            0.0,
            1.0,
            detection["iou_thres"],
            0.05,
            key="iou_thres",
        )

        max_det = st.number_input(
            "Maximum detections",
            min_value=1,
            max_value=1000,
            value=detection["max_det"],
            key="max_det",
        )

    with st.expander("Environmental Parameters"):
        update_interval = st.slider(
            "Update interval (seconds)",
            min_value=1,
            max_value=60,
            value=environment["update_interval"],
            key="env_interval",
        )

        st.caption(
            "Risk weights: Temperature 0.20 | "
            "Pressure 0.15 | Humidity 0.15 | "
            "Wind 0.25 | Vibration 0.25"
        )

    st.session_state.detection_config = {
        "conf_thres": conf_thres,
        "iou_thres": iou_thres,
        "max_det": max_det,
    }

    st.session_state.env_config = {
        "update_interval": update_interval,
    }


def api_request(
    method: str,
    endpoint: str,
    **kwargs,
) -> Dict[str, Any]:
    """Make a request to the local FastAPI server."""

    url = f"{API_BASE_URL}{endpoint}"

    try:
        timeout = kwargs.pop("timeout", 10)

        response = requests.request(
            method,
            url,
            timeout=timeout,
            **kwargs,
        )
        response.raise_for_status()
        return response.json()

    except requests.exceptions.RequestException as exc:
        st.error(f"API Error: {exc}")
        return {}


def get_detection_config() -> Dict[str, Any]:
    """Return the current detection parameters."""

    return st.session_state.get(
        "detection_config",
        {
            "conf_thres": 0.25,
            "iou_thres": 0.45,
            "max_det": 300,
        },
    )


def get_env_config() -> Dict[str, Any]:
    """Return the environmental update settings."""

    return st.session_state.get(
        "env_config",
        {
            "update_interval": 5,
        },
    )
