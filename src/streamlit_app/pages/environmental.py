"""
Environmental monitoring page for Streamlit app.
"""
import streamlit as st
import requests
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, Any, List

from src.streamlit_app.components.operations import kpi_card, panel_heading, status_badge
from src.streamlit_app.components.sidebar import api_request, get_env_config


API_BASE_URL = "http://localhost:8000/api/v1"


def render():
    """Render the environmental monitoring page."""
    st.markdown('<h1 class="main-header">Environmental Monitoring</h1>', unsafe_allow_html=True)

    # Auto-refresh
    config = get_env_config()
    refresh, interval = st.columns([1, 2])
    auto_refresh = refresh.checkbox("Auto-refresh", value=True)
    interval.caption(f"Refresh interval: {config.get('update_interval', 5)} seconds")

    @st.fragment(run_every=config.get('update_interval', 5) if auto_refresh else None)
    def render_content():
        render_current_readings()

        with st.container(border=True, key="env_trends"):
            panel_heading("Historical Trends")
            render_historical_charts()

        with st.container(border=True, key="env_controls"):
            panel_heading("Sensor Controls")
            render_sensor_controls()

    render_content()


def render_current_readings():
    """Render current sensor readings."""
    data = api_request("GET", "/environmental/current")

    if not data:
        st.error("Failed to fetch sensor data")
        return

    status = data.get("sensor_status", {})
    if any(isinstance(item, dict) and item.get("available") and item.get("type") == "mock"
           for item in status.values()):
        st.info("Simulated sensor readings are enabled.")
    sensors, update = st.columns([2.4, 1], gap="small")
    with sensors, st.container(border=True):
        panel_heading("Sensor Status")
        for column, (key, label) in zip(st.columns(3, gap="small"), [
            ("bme280", "BME280"), ("mpu6050", "MPU6050"), ("anemometer", "Anemometer"),
        ]):
            with column:
                sensor = status.get(key, {})
                available = sensor.get("available", False)
                state = "Simulated" if available and sensor.get("type") == "mock" else "Online" if available else "Offline"
                st.caption(label)
                status_badge(state, "ok" if state == "Online" else "muted")
    with update, st.container(border=True):
        panel_heading("Last Update")
        stamp = data.get("timestamp")
        st.write(datetime.fromtimestamp(stamp).strftime("%d %b %Y, %H:%M:%S") if stamp else "Unavailable")

    panel_heading("Current Environmental Readings")
    with st.container(key="env_readings"):
        cols = st.columns(7, gap="small")

    metrics = [
        ("Temperature", data.get('temperature_c'), "°C", 'bme280'),
        ("Pressure", data.get('pressure_hpa'), "hPa", 'bme280'),
        ("Humidity", data.get('humidity_percent'), "%", 'bme280'),
        ("Wind Speed", data.get('wind_speed_ms'), "m/s", 'anemometer'),
        ("Vibration", data.get('vibration_g'), "g", 'mpu6050'),
    ]

    for i, (label, value, unit, sensor) in enumerate(metrics):
        with cols[i]:
            sensor_ok = status.get(sensor, {}).get('available', False)
            if sensor_ok:
                kpi_card(label, f"{value:.2f} {unit}" if value is not None else "N/A")
            else:
                kpi_card(label, "Offline")

    with cols[5]:
        kpi_card("Wind Direction", "Unavailable", "Not reported by sensor API")
    with cols[6]:
        kpi_card("Visibility", "Unavailable", "Not reported by sensor API")



def render_historical_charts():
    """Render historical data charts."""
    # Time range selector
    col1, col2 = st.columns([3, 1])
    with col2:
        hours = st.selectbox("Time Range", [1, 6, 24, 48, 168], index=2, key="env_hours")

    history = api_request("GET", f"/environmental/history?hours={hours}&limit=1000")

    if not history or not history.get('readings'):
        st.info("No historical data available")
        with st.expander("Sensor statistics"):
            render_statistics()
        return

    readings = history['readings']
    df = pd.DataFrame(readings)
    df['datetime'] = pd.to_datetime(df['datetime'], format='ISO8601')

    recent = df.sort_values("datetime")
    recent = recent.loc[recent["datetime"] >= recent["datetime"].max() - pd.Timedelta(minutes=30)]
    left, right = st.columns(2, gap="medium")
    with left, st.container(border=True):
        st.markdown("#### Temperature & Humidity")
        from plotly.subplots import make_subplots
        focus = make_subplots(specs=[[{"secondary_y": True}]])
        for key, label, color, secondary in (
            ("temperature_c", "Temperature (°C)", "#a4bd79", False),
            ("humidity_percent", "Humidity (%)", "#78aee6", True),
        ):
            if key in recent and recent[key].notna().any():
                focus.add_trace(go.Scatter(x=recent["datetime"], y=recent[key], name=label,
                                            line=dict(color=color)), secondary_y=secondary)
        if focus.data:
            focus.update_layout(height=240, margin=dict(l=12, r=12, t=10, b=10),
                                legend=dict(orientation="h", y=-0.22))
            st.plotly_chart(focus, width="stretch")
        else:
            st.info("Temperature and humidity history is unavailable.")
    with right, st.container(border=True):
        st.markdown("#### Wind Speed")
        if "wind_speed_ms" in recent and recent["wind_speed_ms"].notna().any():
            wind = go.Figure(go.Scatter(x=recent["datetime"], y=recent["wind_speed_ms"],
                                        fill="tozeroy", line=dict(color="#a4bd79")))
            wind.update_layout(height=240, margin=dict(l=12, r=12, t=10, b=10), yaxis_title="m/s")
            st.plotly_chart(wind, width="stretch")
        else:
            st.info("Wind speed history is unavailable.")

    with st.expander("All sensor trends"):
        # Create subplot figure
        from plotly.subplots import make_subplots

        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=(
                'Temperature (°C)', 'Pressure (hPa)',
                'Humidity (%)', 'Wind Speed (m/s)',
                'Vibration (g)', 'Risk Score'
            ),
            vertical_spacing=0.12,
            shared_xaxes="all",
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
            height=760,
            margin=dict(l=55, r=24, t=90, b=80),
            title_text=f"Environmental Sensor Trends (Last {hours}h)",
            showlegend=False,
        )

        fig.update_xaxes(showticklabels=False)
        fig.update_xaxes(title_text="Time", showticklabels=True, row=3)

        st.plotly_chart(fig, width="stretch")

    readings_panel, summary_panel = st.columns([2, 1], gap="medium")
    with readings_panel, st.container(border=True):
        st.markdown("#### Recent Readings")
        reading_columns = {
            "datetime": "Time", "temperature_c": "Temperature (°C)", "humidity_percent": "Humidity (%)",
            "pressure_hpa": "Pressure (hPa)", "wind_speed_ms": "Wind (m/s)", "vibration_g": "Vibration (g)",
        }
        columns = {key: label for key, label in reading_columns.items() if key in df}
        st.dataframe(df.sort_values("datetime", ascending=False).loc[:, list(columns)].head(10)
                     .rename(columns=columns), hide_index=True)
    with summary_panel, st.container(border=True):
        st.markdown("#### Environmental Summary")
        risk = api_request("GET", "/risk/current") or {}
        level = risk.get("overall_level")
        score = risk.get("overall_score")
        st.metric("Environmental Operating Risk", level or "Unavailable")
        st.caption(f"Score {score:.2f} / 1" if score is not None else "Risk score unavailable")
        with st.expander("Sensor statistics"):
            render_statistics()

    # Correlation heatmap
    st.markdown("#### Parameter Correlations")

    numeric_cols = ['temperature_c', 'pressure_hpa', 'humidity_percent', 'wind_speed_ms', 'vibration_g', 'risk_score']
    available = [col for col in numeric_cols if col in df and df[col].notna().any()]
    if len(available) < 2:
        st.info("At least two measurements are needed to show correlations.")
        return

    corr_df = df[available].corr()

    fig = px.imshow(
        corr_df,
        text_auto='.2f',
        color_continuous_scale='RdBu_r',
        zmin=-1, zmax=1,
        title="Sensor Parameter Correlation Matrix",
    )
    fig.update_layout(height=400)
    st.plotly_chart(fig, width="stretch")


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