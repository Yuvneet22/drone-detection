
"""
Main entry point for the Anti-Drone Monitoring System.
Professional dark command-center interface.
"""

import sys
from datetime import datetime
from pathlib import Path

import streamlit as st

project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.streamlit_app.pages import (
    dashboard,
    detection,
    model_comparison,
    environmental,
    risk_assessment,
    performance,
    settings,
)
from src.streamlit_app.components.sidebar import render_sidebar
from src.utils.config import get_config


def apply_command_center_theme():
    """Apply a restrained military-style dashboard theme."""

    st.markdown(
        """
        <style>
        [data-testid="stMainBlockContainer"] {
            max-width: 1580px;
            padding-inline: clamp(.8rem, 1.6vw, 1.7rem);
            padding-top: 3rem;
            padding-bottom: 2rem;
        }

        [data-testid="stSidebar"] {
            border-right: 1px solid #35434A;
        }

        [data-testid="stSidebar"] hr {
            margin-block: .75rem;
        }

        .system-name {
            margin: 0;
            color: #e7edf4;
            font-size: 1rem;
            font-weight: 650;
        }

        .system-subtitle {
            margin: .25rem 0 0;
            color: #a6b5c5;
            font-size: .75rem;
        }

        .main-header {
            font-size: clamp(1.35rem, 2vw, 1.8rem);
            letter-spacing: -.03em;
            margin: .15rem 0 .3rem;
            font-weight: 650;
        }

        [data-testid="stMetric"] {
            min-width: 0;
            min-height: 5.25rem;
            background: #1C272D;
            border: 1px solid #35434A;
            border-radius: 6px;
            padding: .65rem .75rem;
        }

        [data-testid="stMetricLabel"] {
            color: #a9bacb;
        }

        [data-testid="stMetricLabel"] p {
            font-size: .82rem;
        }

        [data-testid="stMetricValue"] {
            font-size: 1.35rem;
            line-height: 1.25;
            font-weight: 600;
            font-variant-numeric: tabular-nums;
        }

        [data-testid="stMetricValue"],
        [data-testid="stMetricValue"] * {
            white-space: normal;
            overflow-wrap: anywhere;
            text-overflow: clip;
        }

        [data-testid="stImage"] img {
            border-radius: 6px;
        }

        .operations-header {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: .6rem 1rem;
            background: #1b2424;
            border: 1px solid #35434A;
            border-left: 3px solid #9bbc7a;
            border-radius: 6px;
            padding: .42rem .75rem;
            font-size: 1rem;
            font-weight: 650;
        }

        .operations-header span {
            display: block;
            color: #bac6c0;
            font-size: .78rem;
            font-weight: 400;
        }

        .operations-status {
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: .55rem;
            font-size: .76rem;
            color: #bac6c0;
        }

        .operations-status strong {
            padding: .24rem .5rem;
            border-radius: 4px;
            background: #46332c;
            color: #ffccaa;
        }

        .operations-status .connected {
            background: #344729;
            color: #d9edb7;
        }

        .st-key-operations_nav [role="radiogroup"] {
            gap: .2rem;
        }

        .st-key-operations_nav [role="radiogroup"] label {
            width: 100%;
            padding: .35rem .55rem;
            border: 1px solid transparent;
            border-radius: 6px;
        }

        .st-key-operations_nav [role="radiogroup"] label:has(input:checked) {
            border-color: #5a7042;
            background: #344729;
        }

        [data-testid="stVerticalBlockBorderWrapper"] {
            background: #192222;
            border-radius: 12px;
        }

        [data-testid="stMetric"] {
            border-radius: 9px;
            border-top: 2px solid #758b57;
        }

        @media (min-width: 950px) {
            [data-testid="stSidebar"][aria-expanded="true"] { width: 214px; min-width: 214px; }
            .st-key-dashboard_monitor, .st-key-dashboard_health, .st-key-dashboard_risk {
                min-height: 15rem;
            }
        }
        [data-testid="stSidebarUserContent"] { padding-inline: .8rem; }
        .ops-kpi {
            min-height: 5.15rem; padding: .54rem .7rem; border: 1px solid #35434A;
            border-radius: 6px; background: #1c272d; border-left: 3px solid #66884d;
            display: grid; align-content: center; gap: .15rem;
        }
        .ops-kpi span, .ops-kpi small, .ops-panel-heading span { color: #bac6c0; font-size: .72rem; }
        .ops-kpi strong { font-size: clamp(1rem, 1.6vw, 1.25rem); line-height: 1.2; overflow-wrap: anywhere; }
        .ops-panel-heading {
            display: flex; justify-content: space-between; align-items: center; gap: .35rem;
            font-size: .87rem; border-bottom: 1px solid #35434a; padding-bottom: .44rem;
        }
        .system-row, .risk-value {
            display: flex; align-items: center; justify-content: space-between; gap: .45rem;
            border-bottom: 1px solid #35434a; padding: .37rem 0; font-size: .77rem;
        }
        .system-row strong, .ops-status { border-radius: 4px; padding: .12rem .4rem; font-size: .7rem; }
        .status-ok { background: #344829; color: #d8efbc; }
        .status-caution { background: #4b381c; color: #ffe1a0; }
        .status-danger { background: #4d2927; color: #ffb8ae; }
        .status-muted { background: #283840; color: #ced8df; }
        .risk-value strong { font-size: 1.6rem; font-variant-numeric: tabular-nums; }
        .risk-scale {
            height: .48rem; position: relative; border-radius: 6px; margin: .65rem .24rem;
            background: linear-gradient(to right, #8ab966 0% 25%, #d9bf6a 25% 50%, #d89959 50% 75%, #b9544d 75%);
        }
        .risk-scale span { position: absolute; top: -.15rem; width: 3px; height: .8rem;
                           background: #fff; transform: translateX(-50%); }
        .monitor-empty {
            min-height: 10.5rem; display: grid; place-items: center; text-align: center;
            color: #bac6c0; padding: .6rem; border: 1px dashed #415055; border-radius: 6px;
            background: #10171b; font-size: .82rem;
        }
        [data-testid="stMainBlockContainer"] { padding-top: 2.85rem; }
        [data-testid="stHeader"] { background: #101719; }
        [data-testid="stSidebar"] { background: #151e1d; }
        [data-testid="stSidebarUserContent"] { padding-top: 1.25rem; }
        .operations-header { background: linear-gradient(100deg, #252f2b, #192222); border-left-color: #adcf75; }
        .operations-status .connected::before { content: "●"; color: #9de05b; margin-right: .35rem; }
        .st-key-operations_nav [role="radiogroup"] label { min-height: 2.4rem; cursor: pointer; }
        .st-key-operations_nav [role="radiogroup"] label:has(input:focus-visible) { outline: 2px solid #b8e27c; }
        .st-key-operations_nav [role="radiogroup"] label:has(input:checked) { background: #415631; }
        [data-testid="stVerticalBlockBorderWrapper"] { border-radius: 7px; }
        .ops-panel-heading { background: #293630; border-radius: 4px; padding: .45rem .55rem; }
        .ops-kpi, [data-testid="stMetric"] { background: linear-gradient(135deg, #23302a, #1a2426); }
        [data-testid="stTabs"] button[role="tab"] {
            padding-inline: .85rem; border-radius: 5px 5px 0 0; background: #202b28;
        }
        [data-testid="stTabs"] button[aria-selected="true"] { background: #40532e; color: #eff8e7; }
        [data-testid="stFileUploaderDropzone"] { border: 1px dashed #758775; }
        @media (max-width: 1020px) {
            .st-key-env_readings [data-testid="stHorizontalBlock"],
            .st-key-dashboard_kpis [data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
            .st-key-env_readings [data-testid="stColumn"],
            .st-key-dashboard_kpis [data-testid="stColumn"] { flex: 1 0 28%; min-width: 8rem; }
        }
        @media (max-width: 640px) {
            [data-testid="stMainBlockContainer"] { padding-inline: .65rem; }
            [data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
            [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] { flex-basis: 100%; min-width: 0; }
            .operations-header { align-items: flex-start; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main():
    """Start the Streamlit application."""

    config = get_config()
    dashboard_config = config.load_config("main.yaml").get(
        "dashboard", {}
    )

    st.set_page_config(
        page_title=dashboard_config.get(
            "page_title", "Anti-Drone Detection System"
        ),
        page_icon=":material/shield:",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    apply_command_center_theme()

    selected_page = render_sidebar()
    status = st.session_state.get("operations_api_status", "Unavailable")
    tone = "connected" if status == "Connected" else "unavailable"
    timestamp = datetime.now().astimezone().strftime("%d %b %Y | %H:%M %Z")
    st.markdown(
        f'<div class="operations-header"><div>Anti-Drone Detection System'
        f'<span>Surveillance and detection</span></div><div class="operations-status">'
        f'<strong class="{tone}">API {status}</strong><time>{timestamp}</time></div></div>',
        unsafe_allow_html=True,
    )

    if selected_page == "Dashboard":
        dashboard.render()

    elif selected_page == "Detection":
        detection.render()

    elif selected_page == "Model Comparison":
        model_comparison.render()

    elif selected_page == "Environmental":
        environmental.render()

    elif selected_page == "Risk Assessment":
        risk_assessment.render()

    elif selected_page == "Performance":
        performance.render()

    elif selected_page == "Settings":
        settings.render()


if __name__ == "__main__":
    main()
