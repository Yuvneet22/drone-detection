"""
Dashboard page for Streamlit app.
"""
import streamlit as st
import requests
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, Any, List

from src.streamlit_app.components.sidebar import api_request, get_detection_config


API_BASE_URL = "http://localhost:8000/api/v1"


def render():
    """Render the main dashboard page."""
    st.markdown('<h1 class="main-header">📊 Dashboard</h1>', unsafe_allow_html=True)

    auto_refresh = st.checkbox("Auto-refresh (5s)", value=False)

    @st.fragment(run_every=5 if auto_refresh else None)
    def render_dashboard_content():
        # Fetch data
        col1, col2 = st.columns([2, 1])

        with col1:
            # Current environmental data
            env_data = api_request("GET", "/environmental/current")
            risk_data = api_request("GET", "/risk/current")

            if env_data:
                render_environmental_metrics(env_data)

            if risk_data:
                render_risk_overview(risk_data)

        with col2:
            # Detection stats
            render_detection_stats()

            # System health
            render_system_health()

        # Charts
        st.markdown("---")
        render_charts()

    render_dashboard_content()


def render_environmental_metrics(data: Dict[str, Any]):
    """Render environmental metrics cards."""
    st.markdown("### 🌡️ Environmental Conditions")

    cols = st.columns(5)

    metrics = [
        ("Temperature", data.get('temperature_c'), "°C", "🌡️"),
        ("Pressure", data.get('pressure_hpa'), "hPa", "📊"),
        ("Humidity", data.get('humidity_percent'), "%", "💧"),
        ("Wind Speed", data.get('wind_speed_ms'), "m/s", "💨"),
        ("Vibration", data.get('vibration_g'), "g", "📳"),
    ]

    for i, (label, value, unit, icon) in enumerate(metrics):
        with cols[i]:
            if value is not None:
                st.metric(
                    label=f"{icon} {label}",
                    value=f"{value:.1f} {unit}",
                )
            else:
                st.metric(label=f"{icon} {label}", value="N/A")


def render_risk_overview(data: Dict[str, Any]):
    """Render risk assessment overview."""
    st.markdown("### ⚠️ Risk Assessment")

    overall_score = data.get('overall_score', 0)
    overall_level = data.get('overall_level', 'NORMAL')

    # Risk level color mapping
    level_colors = {
        'NORMAL': '#28a745',
        'MODERATE': '#ffc107',
        'HIGH': '#fd7e14',
        'CRITICAL': '#dc3545',
    }

    color = level_colors.get(overall_level, '#6c757d')

    # Gauge chart for risk score
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=overall_score * 100,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': f"Risk Level: {overall_level}", 'font': {'size': 20}},
        delta={'reference': 25},
        gauge={
            'axis': {'range': [None, 100], 'tickwidth': 1},
            'bar': {'color': color},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 25], 'color': '#28a745'},
                {'range': [25, 50], 'color': '#ffc107'},
                {'range': [50, 75], 'color': '#fd7e14'},
                {'range': [75, 100], 'color': '#dc3545'},
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': overall_score * 100,
            },
        },
    ))

    fig.update_layout(height=250, margin=dict(l=20, r=20, t=50, b=20))
    st.plotly_chart(fig, use_container_width=True)

    # Parameter breakdown
    param_scores = data.get('parameter_scores', [])
    if param_scores:
        df = pd.DataFrame([
            {
                'Parameter': p['parameter'].replace('_', ' ').title(),
                'Value': p['value'],
                'Score': p['score'] * 100,
                'Level': p['level'],
            }
            for p in param_scores
        ])

        fig = px.bar(
            df, x='Parameter', y='Score', color='Level',
            color_discrete_map=level_colors,
            title="Parameter Risk Scores",
        )
        fig.update_layout(height=300, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)


def render_detection_stats():
    """Render detection statistics."""
    st.markdown("### 🎯 Detection Statistics")

    # Fetch recent detections
    results = api_request("GET", "/detect/results/latest")

    if results and results.get('results'):
        detections = results['results'][:10]  # Last 10

        total_detections = sum(d.get('num_detections', 0) for d in detections)
        avg_inference = sum(d.get('inference_time_ms', 0) for d in detections) / len(detections) if detections else 0
        avg_conf = sum(d.get('avg_confidence', 0) for d in detections) / len(detections) if detections else 0

        st.metric("Total Detections (recent)", total_detections)
        st.metric("Avg Inference Time", f"{avg_inference:.1f} ms")
        st.metric("Avg Confidence", f"{avg_conf:.2f}")

        # Recent detections table
        df = pd.DataFrame([
            {
                'Time': d['timestamp'][:19].replace('T', ' '),
                'Type': d['media_type'],
                'Model': d['model_id'],
                'Detections': d['num_detections'],
                'Max Conf': f"{d.get('max_confidence', 0):.2f}",
                'Inference (ms)': f"{d.get('inference_time_ms', 0):.1f}",
            }
            for d in detections
        ])
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info("No recent detections")


def render_system_health():
    """Render system health indicators."""
    st.markdown("### 🏥 System Health")

    health = api_request("GET", "/health/detailed")

    if health:
        components = health.get('components', {})

        # Database
        db_status = components.get('database', 'unknown')
        if db_status == 'healthy':
            st.success("✅ Database")
        else:
            st.error(f"❌ Database: {db_status}")

        # Sensors
        sensors = components.get('sensors', {})
        for sensor, status in sensors.items():
            if isinstance(status, dict):
                available = status.get('available', False)
            else:
                available = status is True

            sensor_name = "Monitoring" if sensor == "monitoring" else sensor.upper()
            if available:
                st.success(f"✅ {sensor_name}")
            else:
                st.warning(f"⚠️ {sensor_name} unavailable")

        # Models
        models = components.get('models', {})
        st.info(f"🤖 Models: {len(models.get('available_types', []))} types available")


def render_charts():
    """Render historical charts."""
    st.markdown("### 📈 Historical Trends")

    # Time range selector
    col1, col2 = st.columns([3, 1])
    with col2:
        hours = st.selectbox("Time Range", [1, 6, 24, 48, 168], index=2)

    # Environmental history chart
    env_history = api_request("GET", f"/environmental/history?hours={hours}&limit=500")

    if env_history and env_history.get('readings'):
        readings = env_history['readings']
        df = pd.DataFrame(readings)
        df['datetime'] = pd.to_datetime(df['datetime'])

        # Create subplots
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=(
                'Temperature (°C)', 'Pressure (hPa)',
                'Humidity (%)', 'Wind Speed (m/s)',
                'Vibration (g)', 'Risk Score'
            ),
            vertical_spacing=0.08,
        )

        params = [
            ('temperature_c', 1, 1),
            ('pressure_hpa', 1, 2),
            ('humidity_percent', 2, 1),
            ('wind_speed_ms', 2, 2),
            ('vibration_g', 3, 1),
            ('risk_score', 3, 2),
        ]

        for param, row, col in params:
            if param in df.columns and df[param].notna().any():
                fig.add_trace(
                    go.Scatter(
                        x=df['datetime'],
                        y=df[param],
                        mode='lines',
                        name=param.replace('_', ' ').title(),
                        line=dict(width=1),
                    ),
                    row=row, col=col,
                )

        fig.update_layout(
            height=600,
            showlegend=False,
            title_text=f"Environmental Trends (Last {hours}h)",
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No historical data available")


def make_subplots(*args, **kwargs):
    """Create subplots using plotly."""
    from plotly.subplots import make_subplots as ms
    return ms(*args, **kwargs)