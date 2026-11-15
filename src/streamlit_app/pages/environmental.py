"""
Environmental monitoring page for Streamlit app.
"""
import streamlit as st
import requests
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import time
from datetime import datetime, timedelta
from typing import Dict, Any, List

from src.streamlit_app.components.sidebar import api_request, get_env_config


API_BASE_URL = "http://localhost:8000/api/v1"


def render():
    """Render the environmental monitoring page."""
    st.markdown('<h1 class="main-header">🌡️ Environmental Monitoring</h1>', unsafe_allow_html=True)

    # Auto-refresh
    config = get_env_config()
    auto_refresh = st.checkbox("Auto-refresh", value=True)

    if auto_refresh:
        refresh_interval = config.get('update_interval', 5)
        time.sleep(refresh_interval)
        st.rerun()

    # Current readings
    st.markdown("### 📊 Current Readings")
    render_current_readings()

    # Historical charts
    st.markdown("---")
    st.markdown("### 📈 Historical Trends")
    render_historical_charts()

    # Statistics
    st.markdown("---")
    st.markdown("### 📋 Statistics")
    render_statistics()

    # Sensor controls
    st.markdown("---")
    st.markdown("### 🔧 Sensor Controls")
    render_sensor_controls()


def render_current_readings():
    """Render current sensor readings."""
    data = api_request("GET", "/environmental/current")

    if not data:
        st.error("Failed to fetch sensor data")
        return

    # Sensor status
    status = data.get('sensor_status', {})

    cols = st.columns(6)

    metrics = [
        ("🌡️ Temperature", data.get('temperature_c'), "°C", 'bme280'),
        ("📊 Pressure", data.get('pressure_hpa'), "hPa", 'bme280'),
        ("💧 Humidity", data.get('humidity_percent'), "%", 'bme280'),
        ("💨 Wind Speed", data.get('wind_speed_ms'), "m/s", 'anemometer'),
        ("📳 Vibration", data.get('vibration_g'), "g", 'mpu6050'),
    ]

    for i, (label, value, unit, sensor) in enumerate(metrics):
        with cols[i]:
            sensor_ok = status.get(sensor, {}).get('available', False)
            if sensor_ok:
                st.metric(label, f"{value:.2f} {unit}" if value is not None else "N/A")
            else:
                st.metric(label, "⚠️ Offline")

    with cols[5]:
        # Overall status
        all_ok = all(status.get(s, {}).get('available', False) for s in ['bme280', 'mpu6050', 'anemometer'])
        if all_ok:
            st.metric("System", "✅ Online")
        else:
            st.metric("System", "⚠️ Partial")

    # Timestamp
    if data.get('timestamp'):
        dt = datetime.fromtimestamp(data['timestamp'])
        st.caption(f"Last updated: {dt.strftime('%Y-%m-%d %H:%M:%S')}")


def render_historical_charts():
    """Render historical data charts."""
    # Time range selector
    col1, col2 = st.columns([3, 1])
    with col2:
        hours = st.selectbox("Time Range", [1, 6, 24, 48, 168], index=2, key="env_hours")

    history = api_request("GET", f"/environmental/history?hours={hours}&limit=1000")

    if not history or not history.get('readings'):
        st.info("No historical data available")
        return

    readings = history['readings']
    df = pd.DataFrame(readings)
    df['datetime'] = pd.to_datetime(df['datetime'])

    # Create subplot figure
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=(
            'Temperature (°C)', 'Pressure (hPa)',
            'Humidity (%)', 'Wind Speed (m/s)',
            'Vibration (g)', 'Risk Score'
        ),
        vertical_spacing=0.08,
        shared_xaxes=True,
    )

    params = [
        ('temperature_c', 1, 1, '#ff7f0e'),
        ('pressure_hpa', 1, 2, '#1f77b4'),
        ('humidity_percent', 2, 1, '#2ca02c'),
        ('wind_speed_ms', 2, 2, '#9467bd'),
        ('vibration_g', 3, 1, '#d62728'),
        ('risk_score', 3, 2, '#8c564b'),
    ]

    for param, row, col, color in params:
        if param in df.columns and df[param].notna().any():
            fig.add_trace(
                go.Scatter(
                    x=df['datetime'],
                    y=df[param],
                    mode='lines',
                    name=param.replace('_', ' ').title(),
                    line=dict(color=color, width=1.5),
                    showlegend=False,
                ),
                row=row, col=col,
            )

            # Add threshold lines for risk parameters
            if param == 'temperature_c':
                fig.add_hline(y=50, line_dash="dash", line_color="red", row=row, col=col)
                fig.add_hline(y=-10, line_dash="dash", line_color="red", row=row, col=col)
            elif param == 'wind_speed_ms':
                fig.add_hline(y=15, line_dash="dash", line_color="red", row=row, col=col)
            elif param == 'vibration_g':
                fig.add_hline(y=2.0, line_dash="dash", line_color="red", row=row, col=col)

    fig.update_layout(
        height=700,
        title_text=f"Environmental Sensor Trends (Last {hours}h)",
        showlegend=False,
    )

    fig.update_xaxes(title_text="Time", row=3, col=1)
    fig.update_xaxes(title_text="Time", row=3, col=2)

    st.plotly_chart(fig, use_container_width=True)

    # Correlation heatmap
    st.markdown("#### Parameter Correlations")

    numeric_cols = ['temperature_c', 'pressure_hpa', 'humidity_percent', 'wind_speed_ms', 'vibration_g', 'risk_score']
    corr_df = df[numeric_cols].corr()

    fig = px.imshow(
        corr_df,
        text_auto='.2f',
        color_continuous_scale='RdBu_r',
        zmin=-1, zmax=1,
        title="Sensor Parameter Correlation Matrix",
    )
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)


def render_statistics():
    """Render statistical summary."""
    stats = api_request("GET", "/environmental/stats?hours=24")

    if not stats:
        st.info("No statistics available")
        return

    st.markdown("#### 24-Hour Statistics")

    cols = st.columns(4)

    metrics = [
        ("Temperature (°C)", stats.get('temperature_c', {})),
        ("Pressure (hPa)", stats.get('pressure_hpa', {})),
        ("Humidity (%)", stats.get('humidity_percent', {})),
        ("Wind Speed (m/s)", stats.get('wind_speed_ms', {})),
    ]

    for i, (label, data) in enumerate(metrics):
        with cols[i]:
            if data and data.get('avg') is not None:
                st.metric(
                    f"Avg {label}",
                    f"{data['avg']:.2f}",
                    delta=f"Min: {data['min']:.2f} / Max: {data['max']:.2f}" if data.get('min') else None,
                )
            else:
                st.metric(f"Avg {label}", "N/A")

    # Additional metrics
    cols2 = st.columns(2)
    with cols2[0]:
        vib = stats.get('vibration_g', {})
        if vib and vib.get('avg') is not None:
            st.metric("Avg Vibration (g)", f"{vib['avg']:.4f}", delta=f"Max: {vib['max']:.4f}")
    with cols2[1]:
        st.metric("Total Readings", stats.get('count', 0))


def render_sensor_controls():
    """Render sensor control panel."""
    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("🔄 Calibrate All Sensors"):
            with st.spinner("Calibrating sensors..."):
                result = api_request("POST", "/environmental/calibrate")
            if result:
                st.success("Calibration completed!")
                st.json(result.get('results', {}))

    with col2:
        if st.button("📊 View Thresholds"):
            thresholds = api_request("GET", "/risk/thresholds")
            if thresholds:
                with st.expander("Risk Thresholds", expanded=True):
                    st.json(thresholds.get('thresholds', {}))

    with col3:
        if st.button("🔍 Sensor Status"):
            status = api_request("GET", "/environmental/status")
            if status:
                with st.expander("Sensor Status", expanded=True):
                    st.json(status)