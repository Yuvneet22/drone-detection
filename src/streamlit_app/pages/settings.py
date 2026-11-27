"""Session controls and read-only backend configuration."""
import streamlit as st

from src.streamlit_app.components.operations import panel_heading, record_table
from src.streamlit_app.components.sidebar import api_request, render_settings
from src.utils.config import get_config


def render():
    st.markdown('<h1 class="main-header">Settings</h1>', unsafe_allow_html=True)
    controls, backend = st.columns(2, gap="small")
    with controls, st.container(border=True):
        panel_heading("Detection and refresh preferences", "Current browser session")
        render_settings()

    config = get_config()
    registry = config.get("model_registry.models", [])
    default = config.get("default_model")
    model = next((entry for entry in registry if entry["id"] == default), {})
    sensors = api_request("GET", "/environmental/status")
    with backend, st.container(border=True):
        panel_heading("Backend configuration")
        record_table(("Setting", "Value"), [
            ("Startup model", model.get("name", default or "Unavailable")),
            ("Model selection", "Use the sidebar to change the active model"),
            ("Input resolution", "Detector-managed"),
            ("Output", "Annotated MP4 downloads are available in Detection"),
        ])
        panel_heading("Sensor mode")
        sources = [item for item in (sensors or {}).values()
                   if isinstance(item, dict) and item.get("available")]
        if any(item.get("type") == "mock" for item in sources):
            st.info("Simulated environmental readings are enabled by the backend.")
        elif sources:
            st.success("The backend reports available sensors.")
        else:
            st.caption("Sensor source unavailable.")
