"""
Risk assessment page for Streamlit app.
"""
import streamlit as st
import requests
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import time
from datetime import datetime, timedelta
from typing import Dict, Any, List

from src.streamlit_app.components.sidebar import api_request


API_BASE_URL = "http://localhost:8000/api/v1"


def render():
    """Render the risk assessment page."""
    st.markdown('<h1 class="main-header">⚠️ Risk Assessment</h1>', unsafe_allow_html=True)

    # Auto-refresh
    auto_refresh = st.checkbox("Auto-refresh (10s)", value=True)
    if auto_refresh:
        time.sleep(10)
        st.rerun()

    # Current risk assessment
    st.markdown("### 🎯 Current Risk Level")
    render_current_risk()

    # Recommendations
    st.markdown("---")
    st.markdown("### 🛡️ Safety Recommendations")
    render_recommendations()

    # Risk history
    st.markdown("---")
    st.markdown("### 📈 Risk History")
    render_risk_history()

    # Risk breakdown
    st.markdown("---")
    st.markdown("### 🔍 Parameter Breakdown")
    render_parameter_breakdown()


def render_current_risk():
    """Render current risk assessment."""
    risk_data = api_request("GET", "/risk/current")

    if not risk_data:
        st.error("Failed to fetch risk data")
        return

    overall_score = risk_data.get('overall_score', 0)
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
        st.plotly_chart(fig, use_container_width=True)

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
            st.plotly_chart(fig, use_container_width=True)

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
            st.dataframe(detail_df, use_container_width=True, hide_index=True)


def render_recommendations():
    """Render safety recommendations."""
    recommendations = api_request("GET", "/risk/recommendations")

    if not recommendations:
        st.info("No recommendations available")
        return

    risk_level = recommendations.get('risk_level', 'NORMAL')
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
        background-color: #f8f9fa;
        border-radius: 0.5rem;
    ">
        <h4 style="color: {color}; margin-top: 0;">Current Risk Level: {risk_level}</h4>
        <p>Risk Score: {recommendations.get('risk_score', 0):.1%}</p>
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
            st.plotly_chart(fig, use_container_width=True)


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
    df['datetime'] = pd.to_datetime(df['datetime'])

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
    st.plotly_chart(fig, use_container_width=True)

    # Risk score over time
    st.markdown("#### Risk Score Trend")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df['datetime'],
        y=df['risk_score'] * 100,
        mode='lines+markers',
        name='Risk Score',
        line=dict(color='#1f77b4', width=2),
        marker=dict(size=4),
    ))

    # Add threshold lines
    fig.add_hline(y=25, line_dash="dash", line_color="#ffc107", annotation_text="Moderate")
    fig.add_hline(y=50, line_dash="dash", line_color="#fd7e14", annotation_text="High")
    fig.add_hline(y=75, line_dash="dash", line_color="#dc3545", annotation_text="Critical")

    fig.update_layout(
        height=400,
        xaxis_title="Time",
        yaxis_title="Risk Score (%)",
        yaxis_range=[0, 100],
    )
    st.plotly_chart(fig, use_container_width=True)

    # Statistics
    stats = api_request("GET", f"/risk/stats?hours={hours}")
    if stats:
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Avg Risk Score", f"{stats.get('average_risk_score', 0):.1%}")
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