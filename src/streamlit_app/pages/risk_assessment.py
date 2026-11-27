"""
Risk assessment page for Streamlit app.
"""
import streamlit as st
import requests
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, Any, List

from src.streamlit_app.components.sidebar import api_request
from src.streamlit_app.pages.dashboard import render_risk_summary
from src.streamlit_app.components.operations import kpi_card, panel_heading


API_BASE_URL = "http://localhost:8000/api/v1"


def render():
    """Render the risk assessment page."""
    st.markdown('<h1 class="main-header">Environmental Operating Risk</h1>', unsafe_allow_html=True)

    # Auto-refresh
    auto_refresh = st.checkbox("Auto-refresh (10s)", value=True)

    @st.fragment(run_every=10 if auto_refresh else None)
    def render_content():
        risk_data = api_request("GET", "/risk/current") or {}
        if "mock" in risk_data.get("sensor_sources", {}).values():
            st.info("This assessment includes simulated sensor readings.")
        score = risk_data.get("overall_score")
        level = risk_data.get("overall_level")
        latest = api_request("GET", "/detect/results/latest") or {}
        recent_box = next((max(boxes, key=lambda box: box.get("confidence") or 0)
                           for item in latest.get("results", [])
                           if (boxes := item.get("bounding_boxes"))), {})
        confidence = recent_box.get("confidence")
        for column, (label, value, context) in zip(st.columns(4, gap="small"), [
            ("Risk category", level or "Unavailable", "Environmental assessment"),
            ("Environmental Operating Risk", f"{score:.2f}" if score is not None else "Unavailable", "Scale 0 to 1"),
            ("Detection confidence", f"{confidence:.0%}" if confidence is not None else "Unavailable", "Latest recorded box"),
            ("Detected class", recent_box.get("class_name") or "Unavailable", "Latest recorded box"),
        ]):
            with column:
                kpi_card(label, value, context)

        factors, assessment = st.columns([1, 1.2], gap="medium")
        with factors, st.container(border=True):
            panel_heading("Risk Factors")
            scores = risk_data.get("parameter_scores", [])
            if scores:
                st.dataframe([{
                    "Parameter": row["parameter"].replace("_", " ").title(),
                    "Reading": row["value"], "Category": row["level"],
                } for row in scores], hide_index=True)
            else:
                st.info("No parameter readings available.")
            with st.expander("Parameter thresholds and breakdown"):
                render_parameter_breakdown()
        with assessment:
            with st.container(border=True, key="risk_current"):
                panel_heading("Risk Assessment Summary")
                render_risk_summary(risk_data)
                if score is not None:
                    with st.expander("Risk gauge and scores"):
                        render_current_risk(risk_data)
            with st.container(border=True, key="risk_recommendations"):
                panel_heading("Recommendations")
                render_recommendations()

        with st.container(border=True, key="risk_history"):
            st.markdown("### Environmental Operating Risk History")
            render_risk_history()


    render_content()


def render_current_risk(risk_data=None):
    """Render current risk assessment."""
    if risk_data is None:
        risk_data = api_request("GET", "/risk/current")

    if not risk_data:
        st.error("Failed to fetch risk data")
        return

    critical_parameters = risk_data.get("critical_parameters", [])
    if critical_parameters:
        st.error("CRITICAL sensor alert - " + ", ".join(p.replace("_", " ") for p in critical_parameters))
    overall_score = risk_data.get("overall_score")
    if overall_score is None:
        st.warning("Incomplete sensor data")
        return
    overall_level = risk_data.get('overall_level', 'NORMAL')

    # Risk level color mapping
    level_colors = {
        'NORMAL': '#28a745',
        'MODERATE': '#ffc107',
        'HIGH': '#fd7e14',
        'CRITICAL': '#dc3545',
    }

    level_icons = {
        'NORMAL': '✅',
        'MODERATE': '⚠️',
        'HIGH': '🟠',
        'CRITICAL': '🔴',
    }

    color = level_colors.get(overall_level, '#6c757d')
    icon = level_icons.get(overall_level, '❓')

    # Main risk display
    col1, col2 = st.columns([1, 2])

    with col1:
        # Large risk level display
        st.markdown(f"""
        <div style="
            background-color: {color};
            color: white;
            padding: 2rem;
            border-radius: 1rem;
            text-align: center;
            margin: 1rem 0;
        ">
            <h1 style="margin: 0;">{icon} {overall_level}</h1>
            <h2 style="margin: 0.5rem 0;">Risk Score: {overall_score:.1%}</h2>
        </div>
        """, unsafe_allow_html=True)

        # Risk gauge
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=overall_score * 100,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Environmental Risk Score", 'font': {'size': 16}},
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
                    'line': {'color': "black", 'width': 4},
                    'thickness': 0.75,
                    'value': overall_score * 100,
                },
            },
        ))
        fig.update_layout(height=250, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig, width="stretch")

    with col2:
        # Parameter scores
        param_scores = risk_data.get('parameter_scores', [])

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

            # Horizontal bar chart
            fig = px.bar(
                df.sort_values('Score'),
                x='Score', y='Parameter',
                color='Level',
                color_discrete_map=level_colors,
                orientation='h',
                title="Parameter Risk Scores",
                text='Score',
            )
            fig.update_traces(texttemplate='%{text:.0f}%', textposition='outside')
            fig.update_layout(
                height=350,
                xaxis_title="Risk Score (%)",
                xaxis_range=[0, 100],
            )
            st.plotly_chart(fig, width="stretch")

            # Detail table
            st.markdown("#### Parameter Details")
            detail_df = pd.DataFrame([
                {
                    'Parameter': p['parameter'].replace('_', ' ').title(),
                    'Current Value': f"{p['value']:.2f}",
                    'Risk Score': f"{p['score']:.1%}",
                    'Level': p['level'],
                    'Weight': f"{risk_data.get('weights', {}).get(p['parameter'], 0):.0%}",
                }
                for p in param_scores
            ])
            st.dataframe(detail_df, width="stretch", hide_index=True)


def render_recommendations():
    """Render safety recommendations."""
    recommendations = api_request("GET", "/risk/recommendations")

    if not recommendations:
        st.info("No recommendations available")
        return

    risk_level = recommendations.get("risk_level")
    risk_score = recommendations.get("risk_score")
    score_label = f"{risk_score:.1%}" if risk_score is not None else "Incomplete sensor data"
    if risk_level is None:
        st.warning("Incomplete sensor data")
        return
    recs = recommendations.get('recommendations', [])
    param_breakdown = recommendations.get('parameter_breakdown', [])

    level_colors = {
        'NORMAL': '#28a745',
        'MODERATE': '#ffc107',
        'HIGH': '#fd7e14',
        'CRITICAL': '#dc3545',
    }

    color = level_colors.get(risk_level, '#6c757d')

    st.markdown(f"""
    <div style="
        border-left: 5px solid {color};
        padding: 1rem;
        background-color: #17222d;
        border-radius: 0.5rem;
    ">
        <h4 style="color: {color}; margin-top: 0;">Current Risk Level: {risk_level}</h4>
        <p>Risk Score: {score_label}</p>
    </div>
    """, unsafe_allow_html=True)

    if recs:
        st.markdown("#### Recommended Actions")
        for i, rec in enumerate(recs, 1):
            # Determine priority based on content
            if any(word in rec.lower() for word in ['immediately', 'suspend', 'critical', 'severe']):
                priority = "🔴 HIGH"
            elif any(word in rec.lower() for word in ['consider', 'monitor', 'increase', 'schedule']):
                priority = "🟡 MEDIUM"
            else:
                priority = "🟢 LOW"

            st.markdown(f"""
            <div style="
                border-left: 3px solid {color};
                padding: 0.5rem 1rem;
                margin: 0.5rem 0;
                background-color: white;
                border-radius: 0.25rem;
            ">
                <strong>{priority} Action {i}:</strong> {rec}
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("No specific recommendations for current risk level")

    # Parameter breakdown
    if param_breakdown:
        with st.expander("📊 Parameter Contribution to Risk"):
            df = pd.DataFrame(param_breakdown)
            fig = px.bar(
                df, x='parameter', y='score',
                color='level',
                color_discrete_map=level_colors,
                title="Parameter Risk Contribution",
            )
            st.plotly_chart(fig, width="stretch")


def render_risk_history():
    """Render risk assessment history."""
    col1, col2 = st.columns([3, 1])
    with col2:
        hours = st.selectbox("Time Range", [1, 6, 24, 48, 168], index=2, key="risk_hours")

    history = api_request("GET", f"/risk/history?hours={hours}&limit=500")

    if not history or not history.get('assessments'):
        st.info("No risk history available")
        return

    assessments = history['assessments']
    df = pd.DataFrame(assessments)
    df['datetime'] = pd.to_datetime(df['datetime'], format='ISO8601')
    df = df.sort_values("datetime")
    df["risk_score"] = pd.to_numeric(df["risk_score"], errors="coerce")
    if "sensor_sources" in df:
        df["Reading source"] = df["sensor_sources"].map(
            lambda sources: ("Includes simulated" if "mock" in sources.values() else "Hardware")
            if isinstance(sources, dict) and sources else "Unknown"
        )
    else:
        df["Reading source"] = "Unknown"

    if df["Reading source"].eq("Includes simulated").any():
        st.caption("History includes assessments based on simulated readings.")

    trend, history_panel = st.columns([1.3, 1], gap="medium")
    with trend, st.container(border=True):
        # Risk score over time
        st.markdown("#### Environmental Operating Risk Trend")

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=df['datetime'],
            y=df['risk_score'] * 100,
            mode='lines+markers',
            name='Risk Score',
            line=dict(color='#a4bd79', width=2),
            marker=dict(size=4),
            fill="tozeroy", fillcolor="rgba(164, 189, 121, .16)",
        ))

        # Add threshold lines
        fig.add_hline(y=25, line_dash="dash", line_color="#ffc107", annotation_text="Moderate")
        fig.add_hline(y=50, line_dash="dash", line_color="#fd7e14", annotation_text="High")
        fig.add_hline(y=75, line_dash="dash", line_color="#dc3545", annotation_text="Critical")

        fig.update_layout(
            height=275,
            margin=dict(l=12, r=12, t=10, b=12),
            xaxis_title="Time",
            yaxis_title="Risk Score (%)",
            yaxis_range=[0, 100],
        )
        st.plotly_chart(fig, width="stretch")
    with history_panel, st.container(border=True):
        st.markdown("#### Recent Risk Assessments")
        history_rows = df.sort_values("datetime", ascending=False).head(10)
        st.dataframe(history_rows[["datetime", "risk_score", "risk_level", "Reading source"]].rename(columns={
            "datetime": "Time", "risk_score": "Risk score", "risk_level": "Category",
        }), hide_index=True, column_config={"Risk score": st.column_config.NumberColumn(format="%.2f")})

    with st.expander("Risk category distribution"):
        # Risk level distribution
        st.markdown("#### Risk Level Distribution")

        level_counts = df['risk_level'].value_counts()

        fig = px.pie(
            values=level_counts.values,
            names=level_counts.index,
            color=level_counts.index,
            color_discrete_map={
                'NORMAL': '#28a745',
                'MODERATE': '#ffc107',
                'HIGH': '#fd7e14',
                'CRITICAL': '#dc3545',
            },
            title=f"Risk Level Distribution (Last {hours}h)",
        )
        st.plotly_chart(fig, width="stretch")

    # Statistics
    stats = api_request("GET", f"/risk/stats?hours={hours}")
    if stats:
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            average_score = stats.get("average_risk_score")
            st.metric("Avg Risk Score", f"{average_score:.1%}" if average_score is not None else "N/A")
        with col2:
            st.metric("Dominant Level", stats.get('current_dominant_level', 'NORMAL'))
        with col3:
            st.metric("Total Assessments", stats.get('total_assessments', 0))
        with col4:
            dist = stats.get('distribution', {})
            critical_pct = stats.get('percentages', {}).get('CRITICAL', 0)
            st.metric("Critical %", f"{critical_pct:.1f}%")


def render_parameter_breakdown():
    """Render detailed parameter breakdown."""
    risk_data = api_request("GET", "/risk/current")

    if not risk_data:
        return

    param_scores = risk_data.get('parameter_scores', [])

    if not param_scores:
        st.info("No parameter data available")
        return

    # Thresholds
    thresholds = api_request("GET", "/risk/thresholds")
    threshold_data = thresholds.get('thresholds', {}) if thresholds else {}

    for param_score in param_scores:
        param = param_score['parameter']
        value = param_score['value']
        score = param_score['score']
        level = param_score['level']

        with st.expander(f"{param.replace('_', ' ').title()}: {value:.2f} (Score: {score:.1%}, Level: {level})"):
            # Show thresholds for this parameter
            if param in threshold_data:
                thresh = threshold_data[param]
                st.markdown("**Thresholds:**")
                thresh_df = pd.DataFrame([
                    {'Level': 'Normal', 'Max': thresh.get('normal_max', 'N/A'), 'Min': thresh.get('normal_min', 'N/A')},
                    {'Level': 'Moderate', 'Max': thresh.get('moderate_max', 'N/A'), 'Min': thresh.get('moderate_min', 'N/A')},
                    {'Level': 'High', 'Max': thresh.get('high_max', 'N/A'), 'Min': thresh.get('high_min', 'N/A')},
                    {'Level': 'Critical', 'Max': thresh.get('critical_max', 'N/A'), 'Min': thresh.get('critical_min', 'N/A')},
                ])
                st.dataframe(thresh_df, hide_index=True)

            # Visual indicator
            level_colors = {
                'NORMAL': '#28a745',
                'MODERATE': '#ffc107',
                'HIGH': '#fd7e14',
                'CRITICAL': '#dc3545',
            }
            color = level_colors.get(level, '#6c757d')

            st.markdown(f"""
            <div style="
                background: linear-gradient(90deg, {color} {score*100}%, #e9ecef {score*100}%);
                height: 20px;
                border-radius: 10px;
                margin: 1rem 0;
            "></div>
            """, unsafe_allow_html=True)