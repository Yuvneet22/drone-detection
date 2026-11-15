"""
Performance monitoring page for Streamlit app.
"""
import streamlit as st
import requests
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from typing import Dict, Any, List

from src.streamlit_app.components.sidebar import api_request


API_BASE_URL = "http://localhost:8000/api/v1"


def render():
    """Render the performance monitoring page."""
    st.markdown('<h1 class="main-header">⚡ Performance Monitoring</h1>', unsafe_allow_html=True)

    # Tabs
    tab1, tab2, tab3 = st.tabs(["🏃 Benchmark", "📊 Model Metrics", "💻 System Resources"])

    with tab1:
        render_benchmark()

    with tab2:
        render_model_metrics()

    with tab3:
        render_system_resources()


def render_benchmark():
    """Render model benchmarking interface."""
    st.markdown("### 🏃 Model Benchmarking")

    # Get available models
    models_data = api_request("GET", "/models")
    models = models_data.get('models', []) if models_data else []

    if not models:
        st.warning("No models available")
        return

    model_options = {m['id']: f"{m['name']} ({m['type']})" for m in models}

    col1, col2 = st.columns(2)
    with col1:
        selected_models = st.multiselect(
            "Select Models",
            options=list(model_options.keys()),
            format_func=lambda x: model_options[x],
            default=[m['id'] for m in models[:3]],
        )
    with col2:
        st.markdown("")  # spacing
        st.markdown("")  # spacing
        compare_all = st.checkbox("Compare All Models", value=False)

    if compare_all:
        selected_models = list(model_options.keys())

    col1, col2, col3 = st.columns(3)
    with col1:
        num_runs = st.number_input("Number of Runs", 10, 500, 100)
    with col2:
        input_size = st.selectbox("Input Size", ["320,320", "640,640", "1280,1280"], index=1)
    with col3:
        st.markdown("")  # spacing

    if st.button("🚀 Run Benchmark", type="primary", disabled=len(selected_models) < 1):
        with st.spinner(f"Benchmarking {len(selected_models)} model(s)..."):
            results = run_benchmark(selected_models, num_runs, input_size)

        if results:
            st.session_state.benchmark_results = results
            st.success("Benchmark completed!")

    # Display results
    if 'benchmark_results' in st.session_state:
        display_benchmark_results(st.session_state.benchmark_results)


def run_benchmark(model_ids: List[str], num_runs: int, input_size: str) -> Dict[str, Any]:
    """Run benchmark via API."""
    try:
        response = requests.post(
            f"{API_BASE_URL}/models/compare/benchmark",
            data={
                "model_ids": model_ids,
                "num_runs": num_runs,
                "input_size": input_size,
            },
            timeout=180,
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Benchmark failed: {str(e)}")
        return None


def display_benchmark_results(results: Dict[str, Any]):
    """Display benchmark results with charts."""
    data = results.get('results', [])

    if not data:
        st.warning("No benchmark results")
        return

    # Filter successful results
    successful = [r for r in data if 'error' not in r]
    failed = [r for r in data if 'error' in r]

    if failed:
        st.warning(f"Failed benchmarks: {', '.join([r['model_id'] for r in failed])}")

    if not successful:
        st.error("All benchmarks failed")
        return

    # Create DataFrame
    df = pd.DataFrame([
        {
            'Model': r.get('model_name', r['model_id']),
            'Type': r.get('model_type', 'unknown'),
            'Mean (ms)': r.get('benchmark', {}).get('mean_ms', 0),
            'Median (ms)': r.get('benchmark', {}).get('median_ms', 0),
            'Std (ms)': r.get('benchmark', {}).get('std_ms', 0),
            'Min (ms)': r.get('benchmark', {}).get('min_ms', 0),
            'Max (ms)': r.get('benchmark', {}).get('max_ms', 0),
            'P95 (ms)': r.get('benchmark', {}).get('p95_ms', 0),
            'P99 (ms)': r.get('benchmark', {}).get('p99_ms', 0),
            'FPS': r.get('benchmark', {}).get('fps', 0),
        }
        for r in successful
    ])

    # Summary metrics
    st.markdown("#### Summary")
    cols = st.columns(4)
    with cols[0]:
        fastest = df.loc[df['Mean (ms)'].idxmin()]
        st.metric("Fastest", fastest['Model'], f"{fastest['Mean (ms)']:.1f} ms")
    with cols[1]:
        highest_fps = df.loc[df['FPS'].idxmax()]
        st.metric("Highest FPS", highest_fps['Model'], f"{highest_fps['FPS']:.1f}")
    with cols[2]:
        st.metric("Models Tested", len(successful))
    with cols[3]:
        st.metric("Runs per Model", num_runs if 'num_runs' in dir() else results.get('num_runs', 'N/A'))

    # Charts
    st.markdown("#### Inference Time Comparison")

    # Bar chart with error bars
    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=df['Model'],
        y=df['Mean (ms)'],
        error_y=dict(type='data', array=df['Std (ms)'], visible=True),
        name='Mean ± Std',
        marker_color='#1f77b4',
    ))

    fig.add_trace(go.Scatter(
        x=df['Model'],
        y=df['P95 (ms)'],
        mode='markers',
        name='P95',
        marker=dict(symbol='diamond', size=10, color='#ff7f0e'),
    ))

    fig.add_trace(go.Scatter(
        x=df['Model'],
        y=df['P99 (ms)'],
        mode='markers',
        name='P99',
        marker=dict(symbol='x', size=10, color='#d62728'),
    ))

    fig.update_layout(
        title="Inference Time (ms) - Lower is Better",
        yaxis_title="Time (ms)",
        height=400,
    )
    st.plotly_chart(fig, use_container_width=True)

    # FPS chart
    fig = px.bar(
        df, x='Model', y='FPS', color='Type',
        title="Frames Per Second - Higher is Better",
        text='FPS',
    )
    fig.update_traces(texttemplate='%{text:.1f}', textposition='outside')
    st.plotly_chart(fig, use_container_width=True)

    # Latency distribution (box plot style)
    st.markdown("#### Latency Distribution")

    fig = go.Figure()
    for _, row in df.iterrows():
        fig.add_trace(go.Box(
            y=[row['Min (ms)'], row['Mean (ms)'] - row['Std (ms)'],
               row['Median (ms)'], row['Mean (ms)'] + row['Std (ms)'], row['Max (ms)']],
            name=row['Model'],
            boxpoints=False,
        ))
    fig.update_layout(
        title="Latency Distribution (Min, Mean±Std, Median, Max)",
        yaxis_title="Time (ms)",
        height=400,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Detailed table
    st.markdown("#### Detailed Results")
    st.dataframe(
        df.style.format({
            'Mean (ms)': '{:.2f}',
            'Median (ms)': '{:.2f}',
            'Std (ms)': '{:.2f}',
            'Min (ms)': '{:.2f}',
            'Max (ms)': '{:.2f}',
            'P95 (ms)': '{:.2f}',
            'P99 (ms)': '{:.2f}',
            'FPS': '{:.1f}',
        }),
        use_container_width=True,
        hide_index=True,
    )


def render_model_metrics():
    """Render model evaluation metrics from comparison jobs."""
    st.markdown("### 📊 Model Evaluation Metrics")

    # Get comparison history
    history = api_request("GET", "/comparison/history?limit=10")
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
        metrics = api_request("GET", f"/comparison/metrics/{job_id}")

        if metrics and metrics.get('metrics'):
            display_model_metrics(metrics['metrics'])


def display_model_metrics(metrics: List[Dict[str, Any]]):
    """Display detailed model metrics."""
    df = pd.DataFrame([
        {
            'Model': m['model_name'],
            'Type': m['model_id'].split('_')[0] if '_' in m['model_id'] else m['model_id'],
            'Precision': m.get('precision', 0),
            'Recall': m.get('recall', 0),
            'F1-Score': m.get('f1_score', 0),
            'mAP@0.5': m.get('mAP50', 0),
            'mAP@0.5:0.95': m.get('mAP50_95', 0),
            'Inference (ms)': m.get('inference_time_ms', 0),
            'FPS': m.get('fps', 0),
            'Params (M)': m.get('parameters', 0) / 1e6 if m.get('parameters') else 0,
            'Size (MB)': m.get('model_size_mb', 0),
        }
        for m in metrics
    ])

    # Metrics table
    st.markdown("#### Evaluation Metrics")
    st.dataframe(
        df.style.format({
            'Precision': '{:.3f}',
            'Recall': '{:.3f}',
            'F1-Score': '{:.3f}',
            'mAP@0.5': '{:.3f}',
            'mAP@0.5:0.95': '{:.3f}',
            'Inference (ms)': '{:.1f}',
            'FPS': '{:.1f}',
            'Params (M)': '{:.1f}',
            'Size (MB)': '{:.1f}',
        }).background_gradient(cmap='RdYlGn', subset=['Precision', 'Recall', 'F1-Score', 'mAP@0.5', 'mAP@0.5:0.95'])
        .background_gradient(cmap='RdYlGn_r', subset=['Inference (ms)']),
        use_container_width=True,
        hide_index=True,
    )

    # Radar chart
    st.markdown("#### Metric Radar Chart")

    metrics_list = ['Precision', 'Recall', 'F1-Score', 'mAP@0.5', 'mAP@0.5:0.95']

    fig = go.Figure()
    for _, row in df.iterrows():
        values = [row[m] for m in metrics_list]
        fig.add_trace(go.Scatterpolar(
            r=values + [values[0]],
            theta=metrics_list + [metrics_list[0]],
            fill='toself',
            name=row['Model'],
            line=dict(width=2),
        ))

    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        showlegend=True,
        height=500,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Speed vs Accuracy
    st.markdown("#### Speed vs Accuracy Trade-off")

    fig = px.scatter(
        df,
        x='Inference (ms)',
        y='mAP@0.5',
        text='Model',
        color='Type',
        size='Params (M)',
        hover_data=['FPS', 'Size (MB)', 'F1-Score'],
        title="Inference Time vs Detection Accuracy",
    )
    fig.update_traces(textposition='top center')
    fig.update_xaxes(title="Inference Time (ms) →")
    fig.update_yaxes(title="mAP@0.5 →")
    st.plotly_chart(fig, use_container_width=True)


def render_system_resources():
    """Render system resource monitoring."""
    st.markdown("### 💻 System Resources")

    try:
        import psutil

        # CPU
        col1, col2 = st.columns(2)
        with col1:
            cpu_percent = psutil.cpu_percent(interval=1)
            st.metric("CPU Usage", f"{cpu_percent:.1f}%")

            # CPU per core
            cpu_per_core = psutil.cpu_percent(percpu=True)
            fig = px.bar(
                x=list(range(len(cpu_per_core))),
                y=cpu_per_core,
                title="CPU Usage per Core",
            )
            fig.update_layout(height=200, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            # Memory
            mem = psutil.virtual_memory()
            st.metric("Memory Usage", f"{mem.percent:.1f}%",
                     delta=f"{mem.used / 1e9:.1f} / {mem.total / 1e9:.1f} GB")

            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=mem.percent,
                title={'text': "Memory %"},
                gauge={'axis': {'range': [0, 100]},
                       'steps': [{'range': [0, 100], 'color': "lightgray"}],
                       'bar': {'color': "#1f77b4"}},
            ))
            fig.update_layout(height=200)
            st.plotly_chart(fig, use_container_width=True)

        # Disk
        disk = psutil.disk_usage('/')
        st.metric("Disk Usage", f"{disk.percent:.1f}%",
                 delta=f"{disk.used / 1e9:.1f} / {disk.total / 1e9:.1f} GB")

        # GPU (if available)
        try:
            import GPUtil
            gpus = GPUtil.getGPUs()
            if gpus:
                st.markdown("#### GPU Status")
                for gpu in gpus:
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric(f"GPU {gpu.id}", f"{gpu.load*100:.1f}% Load")
                    with col2:
                        st.metric("Memory", f"{gpu.memoryUsed:.0f}/{gpu.memoryTotal:.0f} MB")
                    with col3:
                        st.metric("Temperature", f"{gpu.temperature}°C")
        except ImportError:
            pass

    except ImportError:
        st.warning("psutil not installed. System monitoring unavailable.")
        st.code("pip install psutil")


import requests