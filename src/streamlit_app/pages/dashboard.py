"""
Dashboard page for Streamlit app.
"""
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from typing import Dict, Any

from src.streamlit_app.components.sidebar import api_request, get_detection_config
from src.streamlit_app.components.operations import kpi_card, panel_heading, record_table, status_badge


def render():
    """Render the three-row operations dashboard."""
    apply_dashboard_layout()
    title, controls = st.columns([5, 1])
    with title:
        st.markdown('<h1 class="main-header">Dashboard</h1>', unsafe_allow_html=True)
    with controls:
        st.button("Refresh", width="stretch", key="dashboard_refresh")
        auto_refresh = st.checkbox("Auto-refresh (5s)", value=False)

    @st.fragment(run_every=5 if auto_refresh else None)
    def dashboard_rows():
        recent = api_request("GET", "/detect/results/latest")
        models = api_request("GET", "/detect/models") or {}
        risk = api_request("GET", "/risk/current") or {}
        records = (recent or {}).get("results", [])
        active = models.get("active_model")
        model_name = next((model["name"] for model in models.get("models", [])
                           if model["id"] == active), active or "Unavailable")

        with st.container(key="dashboard_kpis"):
            columns = st.columns(4, gap="small")
            for column, (label, value, note, icon) in zip(columns, [
                ("Total Detections", sum(row.get("num_detections") or 0 for row in records)
                 if recent else "Unavailable", "Recent stored records", "⊕"),
                ("Active Cameras", int(bool(st.session_state.get("live_active"))), "This session", "▣"),
                ("Alerts Today", "Unavailable", "No alert counter", "⚠"),
                ("Active Model", model_name, "Detection checkpoint", "◈"),
            ]):
                with column:
                    kpi_card(label, value, note, icon=icon)

        monitor, health, assessment = st.columns([2.1, 1.06, 1.06], gap="small")
        with monitor, st.container(border=True, key="dashboard_monitor"):
            render_monitor()
        with health, st.container(border=True, key="dashboard_health"):
            panel_heading("System Status")
            render_system_health()
        with assessment, st.container(border=True, key="dashboard_risk"):
            panel_heading("Environmental Operating Risk")
            render_risk_summary(risk)

        activity, history = st.columns([1, 1.08], gap="small")
        with activity, st.container(border=True, key="dashboard_activity"):
            panel_heading("Detection Activity", "Recent stored records")
            render_activity(records)
        with history, st.container(border=True, key="dashboard_records"):
            panel_heading("Recent Detections")
            render_detection_stats(records)

        with st.expander("Environmental readings and trends"):
            env_data = api_request("GET", "/environmental/current")
            if env_data:
                render_environmental_metrics(env_data)
            if risk.get("parameter_scores"):
                render_risk_overview(risk)
            render_charts()

    dashboard_rows()


def apply_dashboard_layout():
    """Apply styles scoped to the dashboard's operational panels."""
    st.markdown("""
    <style>
    .st-key-dashboard_kpis .ops-kpi-with-icon {
        grid-template-columns: 2rem minmax(0, 1fr);
        border-left: 1px solid #35434a;
        gap: .1rem .65rem;
    }
    .st-key-dashboard_kpis .ops-kpi-with-icon > :not(.ops-kpi-icon) { grid-column: 2; }
    .st-key-dashboard_kpis .ops-kpi-icon {
        grid-row: 1 / span 3; align-self: center; justify-self: center;
        color: #a7c580; font-size: 1.45rem;
    }
    .st-key-dashboard_kpis .ops-kpi-with-icon strong { font-size: 1.3rem; }
    .st-key-dashboard_monitor [data-testid="stImage"] img {
        max-height: 17rem; object-fit: contain; background: #10171b;
    }
    .st-key-dashboard_monitor .monitor-empty { min-height: 11rem; }
    .st-key-dashboard_risk .ops-status {
        display: block; padding: .48rem .6rem; text-align: center; font-weight: 650;
    }
    .st-key-dashboard_risk .risk-value { margin-top: .4rem; }
    .ops-records { overflow: auto; }
    .ops-records table { width: 100%; border-collapse: collapse; font-size: .75rem; }
    .ops-records th, .ops-records td { padding: .42rem .5rem; text-align: left; white-space: nowrap; }
    .ops-records th { background: #2b382c; color: #edf1e6; font-weight: 650; }
    .ops-records td { border-bottom: 1px solid #35434a; }
    .ops-records tr:nth-child(even) td { background: #1d282a; }
    </style>
    """, unsafe_allow_html=True)


def render_monitor():
    panel_heading("Detection Monitor")
    camera_active = st.session_state.get("live_active", False)
    show_camera = st.toggle("Webcam", value=camera_active, key="dashboard_camera_mode",
                            disabled=camera_active)
    if show_camera or camera_active:
        from src.streamlit_app.pages.detection import render_live_stream

        render_live_stream(get_detection_config())
        return

    image = st.session_state.get("latest_detection_preview")
    if image:
        st.image(image, width="stretch", caption="Latest annotated image in this session")
    else:
        st.markdown('<div class="monitor-empty">Run image detection to see the annotated result here.</div>',
                    unsafe_allow_html=True)


def render_risk_summary(risk):
    if "mock" in risk.get("sensor_sources", {}).values():
        st.caption("Includes simulated sensor readings")
    score = risk.get("overall_score")
    level = risk.get("overall_level")
    if level:
        status_badge(level, {"NORMAL": "ok", "MODERATE": "caution",
                             "HIGH": "danger", "CRITICAL": "danger"}.get(level, "muted"))
    if score is None:
        st.caption("Incomplete sensor data")
    else:
        value = min(1.0, max(0.0, float(score)))
        st.markdown(
            f'<div class="risk-value">Risk score <strong>{value:.2f}</strong></div>'
            f'<div class="risk-scale" role="img" aria-label="Risk score {value:.2f} of 1">'
            f'<span style="left:{value * 100:.2f}%"></span></div>',
            unsafe_allow_html=True,
        )
    if risk.get("critical_parameters"):
        st.error("Critical sensors: " + ", ".join(risk["critical_parameters"]))


def render_activity(records):
    if not records:
        st.info("No recent detection activity.")
        return
    df = pd.DataFrame(records)
    minutes = pd.to_datetime(df["timestamp"], format="ISO8601", errors="coerce").dt.floor("min")
    counts = df.groupby(minutes)["num_detections"].sum().sort_index()
    if counts.empty:
        st.info("No dated detection records.")
        return
    fig = go.Figure(go.Scatter(
        x=counts.index, y=counts.values, mode="lines+markers", fill="tozeroy",
        fillcolor="rgba(153, 188, 110, .18)", line=dict(color="#9bbc6e", width=2),
        hovertemplate="%{x|%H:%M}<br>%{y} detections<extra></extra>",
    ))
    fig.update_layout(
        height=213, margin=dict(l=33, r=12, t=12, b=35),
        yaxis=dict(rangemode="tozero", gridcolor="#34413e"),
        plot_bgcolor="#192222", paper_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(tickformat="%H:%M", nticks=6)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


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

    critical_parameters = data.get("critical_parameters", [])
    if critical_parameters:
        st.error("CRITICAL sensor alert - " + ", ".join(p.replace("_", " ") for p in critical_parameters))
    overall_score = data.get("overall_score")
    if overall_score is None:
        st.warning("Incomplete sensor data")
        return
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
    st.plotly_chart(fig, width="stretch")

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
        st.plotly_chart(fig, width="stretch")


def render_detection_stats(detections):
    """Display recent records already returned by the detection API."""

    if not detections:
        st.info("No recent detections.")
        return
    rows = []
    for record in detections[:10]:
        classes = dict.fromkeys(box["class_name"] for box in record.get("bounding_boxes", [])
                                if box.get("class_name"))
        confidence = record.get("max_confidence")
        rows.append({
            "Time": record["timestamp"][:19].replace("T", " "),
            "Source": record["media_type"],
            "Class": ", ".join(classes) or "Unavailable",
            "Confidence": confidence,
            "Model": record["model_id"],
            "Video job": record.get("job_id"),
            "Frame": record.get("frame_number"),
            "Detections": record["num_detections"],
            "Inference (ms)": record.get("inference_time_ms"),
        })
    record_table(("Time", "Source", "Class", "Confidence"), [
        (row["Time"], row["Source"], row["Class"],
         f"{row['Confidence']:.2f}" if row["Confidence"] is not None else "Unavailable")
        for row in rows[:5]
    ])
    with st.expander("All recent record fields"):
        st.dataframe(rows, width="stretch", hide_index=True, column_config={
            "Confidence": st.column_config.NumberColumn(format="%.2f"),
            "Inference (ms)": st.column_config.NumberColumn(format="%.1f"),
        })


def render_system_health():
    """Render system health indicators."""
    st.markdown("### 🏥 System Health")

    health = api_request("GET", "/health/detailed")
    if not health:
        st.info("System status unavailable.")
        return
    components = health.get("components", {})
    sensors = components.get("sensors", {})
    rows = [
        {"Component": "API", "Status": "Connected"},
        {"Component": "Database", "Status": "Healthy" if components.get("database") == "healthy" else "Check status"},
    ]
    for key, label in (("bme280", "BME280"), ("mpu6050", "MPU6050"), ("anemometer", "Anemometer")):
        sensor = sensors.get(key)
        if isinstance(sensor, dict):
            state = ("Simulated" if sensor.get("type") == "mock" else "Online") if sensor.get("available") else "Offline"
        else:
            state = "Unavailable" if sensor is None else "Online" if sensor else "Offline"
        rows.append({"Component": label, "Status": state})
    from html import escape
    markup = "".join(
        f'<div class="system-row"><span>{escape(row["Component"])}</span>'
        f'<strong class="status-{"ok" if row["Status"] in {"Connected", "Healthy", "Online"} else "muted"}">'
        f'{escape(row["Status"])}</strong></div>' for row in rows
    )
    st.markdown(markup, unsafe_allow_html=True)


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
        df['datetime'] = pd.to_datetime(df['datetime'], format='ISO8601')

        # Create subplots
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
            height=740,
            margin=dict(l=55, r=24, t=90, b=72),
            showlegend=False,
            title_text=f"Environmental Trends (Last {hours}h)",
        )
        fig.update_xaxes(showticklabels=False)
        fig.update_xaxes(showticklabels=True, row=3)
        st.plotly_chart(fig, width="stretch")
    else:
        st.info("No historical data available")


def make_subplots(*args, **kwargs):
    """Create subplots using plotly."""
    from plotly.subplots import make_subplots as ms
    return ms(*args, **kwargs)