"""
Model comparison page for Streamlit app.
"""
import streamlit as st
import requests
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import time
from typing import Dict, Any, List

from src.streamlit_app.components.sidebar import api_request


API_BASE_URL = "http://localhost:8000/api/v1"


def render():
    """Render the model comparison page."""
    st.markdown('<h1 class="main-header">📈 Model Comparison</h1>', unsafe_allow_html=True)

    # Tabs
    tab1, tab2, tab3 = st.tabs(["🏁 Run Comparison", "📊 Results", "📋 History"])

    with tab1:
        render_run_comparison()

    with tab2:
        render_comparison_results()

    with tab3:
        render_comparison_history()


def render_run_comparison():
    """Render comparison configuration and execution."""
    st.markdown("### 🏁 Run Model Comparison")

    # Get available models
    models_data = api_request("GET", "/models")
    models = models_data.get('models', []) if models_data else []

    if not models:
        st.warning("No models available. Please check API connection.")
        return

    # Model selection
    st.markdown("#### Select Models to Compare")

    model_options = {m['id']: f"{m['name']} ({m['type']})" for m in models}
    selected_models = st.multiselect(
        "Models",
        options=list(model_options.keys()),
        format_func=lambda x: model_options[x],
        default=[m['id'] for m in models[:3]],  # Default to first 3
    )

    # Dataset selection
    st.markdown("#### Dataset Configuration")
    col1, col2 = st.columns(2)
    with col1:
        dataset_name = st.text_input("Dataset Name", value="drone_test")
    with col2:
        dataset_split = st.selectbox("Split", ["test", "val", "train"])

    job_name = st.text_input("Job Name (optional)", placeholder="e.g., comparison_2024_01_15")

    # Run comparison
    if st.button("🚀 Start Comparison", type="primary", disabled=len(selected_models) < 2):
        if len(selected_models) < 2:
            st.error("Please select at least 2 models to compare")
        else:
            with st.spinner("Running comparison..."):
                job_id = run_comparison_job(
                    selected_models,
                    dataset_name,
                    dataset_split,
                    job_name,
                )

            if job_id:
                st.success(f"Comparison started! Job ID: {job_id}")
                st.info("Switch to the **Results** tab to monitor progress.")

    # Quick benchmark
    st.markdown("---")
    st.markdown("#### ⚡ Quick Benchmark (Inference Speed Only)")

    benchmark_models = st.multiselect(
        "Models for Benchmark",
        options=list(model_options.keys()),
        format_func=lambda x: model_options[x],
        default=[m['id'] for m in models[:4]],
        key="bench_models"
    )

    col1, col2 = st.columns(2)
    with col1:
        num_runs = st.number_input("Number of Runs", 10, 500, 50)
    with col2:
        input_size = st.selectbox("Input Size", ["320,320", "640,640", "1280,1280"])

    if st.button("🏃 Run Benchmark", disabled=len(benchmark_models) == 0):
        with st.spinner("Benchmarking models..."):
            results = run_benchmark(benchmark_models, num_runs, input_size)

        if results:
            display_benchmark_results(results)


def run_comparison_job(
    model_ids: List[str],
    dataset_name: str,
    dataset_split: str,
    job_name: str,
) -> str:
    """Run model comparison via API."""
    try:
        response = requests.post(
            f"{API_BASE_URL}/comparison/run",
            data={
                "model_ids": model_ids,
                "dataset_name": dataset_name,
                "dataset_split": dataset_split,
                "job_name": job_name,
            },
            timeout=30,
        )
        response.raise_for_status()
        return response.json().get('job_id')
    except requests.exceptions.RequestException as e:
        st.error(f"Failed to start comparison: {str(e)}")
        return None


def run_benchmark(
    model_ids: List[str],
    num_runs: int,
    input_size: str,
) -> Dict[str, Any]:
    """Run quick benchmark via API."""
    try:
        response = requests.post(
            f"{API_BASE_URL}/models/compare/benchmark",
            data={
                "model_ids": model_ids,
                "num_runs": num_runs,
                "input_size": input_size,
            },
            timeout=120,
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Benchmark failed: {str(e)}")
        return None


def display_benchmark_results(results: Dict[str, Any]):
    """Display benchmark results."""
    st.markdown("#### Benchmark Results")

    data = results.get('results', [])

    if not data:
        st.warning("No benchmark results")
        return

    # Create DataFrame
    df = pd.DataFrame([
        {
            'Model': r.get('model_name', r['model_id']),
            'Type': r.get('model_type', 'unknown'),
            'Mean (ms)': r.get('benchmark', {}).get('mean_ms', 0),
            'FPS': r.get('benchmark', {}).get('fps', 0),
            'P95 (ms)': r.get('benchmark', {}).get('p95_ms', 0),
            'P99 (ms)': r.get('benchmark', {}).get('p99_ms', 0),
        }
        for r in data if 'error' not in r
    ])

    # Bar chart for FPS
    fig = px.bar(
        df, x='Model', y='FPS', color='Type',
        title="Inference Speed (FPS)",
        text='FPS',
    )
    fig.update_traces(texttemplate='%{text:.1f}', textposition='outside')
    st.plotly_chart(fig, use_container_width=True)

    # Bar chart for latency
    fig = px.bar(
        df, x='Model', y='Mean (ms)', color='Type',
        title="Mean Inference Time (ms)",
        text='Mean (ms)',
    )
    fig.update_traces(texttemplate='%{text:.1f}', textposition='outside')
    st.plotly_chart(fig, use_container_width=True)

    # Detailed table
    st.dataframe(df, use_container_width=True, hide_index=True)


def render_comparison_results():
    """Render comparison results."""
    st.markdown("### 📊 Comparison Results")

    # Get recent comparison jobs
    history = api_request("GET", "/comparison/history?limit=20")
    jobs = history.get('history', []) if history else []

    if not jobs:
        st.info("No comparison jobs found. Run a comparison first.")
        return

    # Job selector
    job_options = {f"{j['job_name']} ({j['job_id'][:8]})": j['job_id'] for j in jobs}
    selected_job = st.selectbox(
        "Select Comparison Job",
        options=list(job_options.keys()),
    )

    if selected_job:
        job_id = job_options[selected_job]
        result = api_request("GET", f"/comparison/results/{job_id}")

        if result:
            display_comparison_result(result)


def display_comparison_result(result: Dict[str, Any]):
    """Display detailed comparison result."""
    models = result.get('models', [])
    best_model = result.get('best_model_id', '')

    if not models:
        st.warning("No model results available")
        return

    # Summary
    st.markdown("#### Summary")

    # Best model badge
    if best_model:
        best_model_data = next((m for m in models if m['model_id'] == best_model), None)
        if best_model_data:
            st.success(f"🏆 Best Model: **{best_model_data['model_name']}** (mAP@0.5: {best_model_data.get('mAP50', 0):.3f})")

    # Metrics table
    df = pd.DataFrame([
        {
            'Model': m['model_name'],
            'Type': m['model_type'],
            'Precision': f"{m.get('precision', 0):.3f}",
            'Recall': f"{m.get('recall', 0):.3f}",
            'F1-Score': f"{m.get('f1_score', 0):.3f}",
            'mAP@0.5': f"{m.get('mAP50', 0):.3f}",
            'mAP@0.5:0.95': f"{m.get('mAP50_95', 0):.3f}",
            'Inference (ms)': f"{m.get('inference_time_ms', 0):.1f}",
            'FPS': f"{m.get('fps', 0):.1f}",
            'Params (M)': f"{m.get('parameters', 0) / 1e6:.1f}",
            'Size (MB)': f"{m.get('model_size_mb', 0):.1f}",
        }
        for m in models if 'error' not in m
    ])

    # Highlight best model row
    def highlight_best(row):
        if row['Model'] == best_model_data['model_name'] if best_model_data else False:
            return ['background-color: #d4edda'] * len(row)
        return [''] * len(row)

    st.dataframe(
        df.style.apply(highlight_best, axis=1),
        use_container_width=True,
        hide_index=True,
    )

    # Radar chart for metric comparison
    st.markdown("#### Metric Comparison (Radar Chart)")

    metrics = ['Precision', 'Recall', 'F1-Score', 'mAP@0.5', 'mAP@0.5:0.95']

    fig = go.Figure()

    for m in models:
        if 'error' in m:
            continue
        values = [
            m.get('precision', 0),
            m.get('recall', 0),
            m.get('f1_score', 0),
            m.get('mAP50', 0),
            m.get('mAP50_95', 0),
        ]
        fig.add_trace(go.Scatterpolar(
            r=values + [values[0]],  # Close the polygon
            theta=metrics + [metrics[0]],
            fill='toself',
            name=m['model_name'],
            line=dict(width=2),
        ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 1]),
        ),
        showlegend=True,
        height=500,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Speed vs Accuracy trade-off
    st.markdown("#### Speed vs Accuracy Trade-off")

    fig = px.scatter(
        df,
        x='Inference (ms)',
        y='mAP@0.5',
        text='Model',
        color='Type',
        size='Params (M)',
        hover_data=['FPS', 'Size (MB)'],
        title="Inference Time vs mAP@0.5",
    )
    fig.update_traces(textposition='top center')
    fig.update_xaxes(title="Inference Time (ms) - Lower is Better")
    fig.update_yaxes(title="mAP@0.5 - Higher is Better")
    st.plotly_chart(fig, use_container_width=True)


def render_comparison_history():
    """Render comparison job history."""
    st.markdown("### 📋 Comparison History")

    history = api_request("GET", "/comparison/history?limit=50")
    jobs = history.get('history', []) if history else []

    if not jobs:
        st.info("No comparison history")
        return

    df = pd.DataFrame([
        {
            'Job Name': j['job_name'],
            'Job ID': j['job_id'][:8] + '...',
            'Dataset': j['dataset_name'],
            'Status': j['status'],
            'Best Model': j['best_model_id'] or 'N/A',
            'Models': j['model_count'],
            'Time': j['timestamp'][:19].replace('T', ' '),
        }
        for j in jobs
    ])

    # Status color coding
    def color_status(val):
        colors = {
            'COMPLETED': '🟢',
            'RUNNING': '🟡',
            'PENDING': '⚪',
            'FAILED': '🔴',
        }
        return colors.get(val, '⚪')

    df['Status'] = df['Status'].apply(lambda x: f"{color_status(x)} {x}")

    st.dataframe(df, use_container_width=True, hide_index=True)

    # Actions
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🔄 Refresh"):
            st.rerun()
    with col2:
        if st.button("🗑️ Clear History"):
            st.warning("Clear history functionality not implemented")