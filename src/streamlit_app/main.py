"""
Streamlit Dashboard for Anti-Drone Detection System
Main entry point for the Streamlit application.
"""
import streamlit as st
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.streamlit_app.pages import (
    dashboard, detection, model_comparison,
    environmental, risk_assessment, performance
)
from src.streamlit_app.components.sidebar import render_sidebar
from src.utils.config import get_config


def main():
    """Main Streamlit application."""
    # Page configuration
    config = get_config()
    dashboard_config = config.load_config("main.yaml").get('dashboard', {})

    st.set_page_config(
        page_title=dashboard_config.get('page_title', "Anti-Drone Detection System"),
        page_icon=dashboard_config.get('page_icon', "🛸"),
        layout=dashboard_config.get('layout', "wide"),
        initial_sidebar_state="expanded",
    )

    # Custom CSS
    st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .status-normal { color: #28a745; }
    .status-moderate { color: #ffc107; }
    .status-high { color: #fd7e14; }
    .status-critical { color: #dc3545; }
    </style>
    """, unsafe_allow_html=True)

    # Render sidebar and get selected page
    selected_page = render_sidebar()

    # Route to selected page
    if selected_page == "📊 Dashboard":
        dashboard.render()
    elif selected_page == "🎯 Detection":
        detection.render()
    elif selected_page == "📈 Model Comparison":
        model_comparison.render()
    elif selected_page == "🌡️ Environmental":
        environmental.render()
    elif selected_page == "⚠️ Risk Assessment":
        risk_assessment.render()
    elif selected_page == "⚡ Performance":
        performance.render()


if __name__ == "__main__":
    main()