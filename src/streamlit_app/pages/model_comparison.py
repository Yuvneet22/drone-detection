"""
Model comparison page for Streamlit app.
"""
import hashlib
import json
import streamlit as st
import requests
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import time
from typing import Dict, Any, List

from src.streamlit_app.components.sidebar import api_request, model_training_label
from src.streamlit_app.components.operations import panel_heading
from src.utils.config import get_config


API_BASE_URL = "http://localhost:8000/api/v1"


def render():
    """Render the model comparison page."""
    st.markdown('<h1 class="main-header">Model Comparison</h1>', unsafe_allow_html=True)

    render_saved_nano_comparison()

    # Tabs
    tab1, tab2, tab3 = st.tabs(["Run Comparison", "Results", "History"])

    with tab1:
        render_run_comparison()

    with tab2:
        render_verified_dut_results()
        render_comparison_results()

    with tab3:
        render_comparison_history()


def render_saved_nano_comparison():
    """Compare the two measured DUT runs after verifying checkpoint provenance."""
    config = get_config()
    artifact = config.get_path("results_root") / "dut_nano_comparison_20261124_144643" / "comparison.json"
    paths = {
        "original": ("Original Nano", "models/weights/yolo11n_drone.pt"),
        "database1_trained": ("Database1 Nano (10 epochs)", "models/weights/yolo11n_database1_trained.pt"),
    }
    names = {"precision": "Precision", "recall": "Recall", "f1_score": "F1",
             "mAP50": "mAP@50", "mAP50_95": "mAP@50-95"}
    values = []
    try:
        results = json.loads(artifact.read_text(encoding="utf-8"))["results"]
        for key, (label, path) in paths.items():
            result = results[key]
            with (config.project_root / path).open("rb") as file:
                if hashlib.file_digest(file, "sha256").hexdigest() != result["checkpoint_sha256"]:
                    raise ValueError("Checkpoint hash differs from the saved test")
            metrics = result["metrics_fraction"]
            values.append({"Checkpoint": label, **{title: metrics[name] * 100 for name, title in names.items()}})
    except (OSError, ValueError, TypeError, KeyError):
        st.info("Saved Nano comparison is unavailable for the installed checkpoints.")
        return

    with st.container(border=True):
        panel_heading("Original vs fine-tuned Nano", "DUT Anti-UAV official test")
        chart, table = st.columns([1.4, 1], gap="small")
        frame = pd.DataFrame(values)
        with chart:
            long = frame.melt(id_vars="Checkpoint", var_name="Metric", value_name="Percent")
            fig = px.bar(long, x="Metric", y="Percent", color="Checkpoint", barmode="group",
                         color_discrete_sequence=["#b6df83", "#6d9c9d"], range_y=[0, 100])
            fig.update_layout(height=250, margin=dict(l=8, r=8, t=8, b=8),
                              legend=dict(orientation="h", y=1.12))
            st.plotly_chart(fig, width="stretch")
        with table:
            st.dataframe(frame, hide_index=True, width="stretch",
                         column_config={label: st.column_config.NumberColumn(format="%.2f%%")
                                        for label in names.values()})
            st.caption("2,200 images at 640 px. Precision, recall and F1 use confidence 0.25 and matching IoU 0.50.")
            st.caption("Inference time and FPS were not measured in this accuracy run. Run a benchmark below for speed.")


def render_verified_dut_results():
    """Show the saved DUT run only when it matches the installed registry checkpoint."""
    config = get_config()
    model = next((row for row in config.load_config("main.yaml")["model_registry"]["models"]
                  if row["id"] == "drone_yolo11n"), None)
    artifact = config.get_path("results_root") / "chapter_5_drone_accuracy" / "dut_test" / "accuracy_results.json"
    with st.container(border=True):
        panel_heading("Verified Drone YOLO11 Nano", "Saved DUT Anti-UAV evaluation")
        try:
            if not model:
                raise ValueError("Drone checkpoint is not registered")
            report = json.loads(artifact.read_text(encoding="utf-8"))
            checkpoint = config.project_root / model["weights"]
            with checkpoint.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
            if digest != report["checkpoint_sha256"]:
                raise ValueError("The installed checkpoint does not match the saved evaluation")
            settings = report["settings"]
            values = report["metrics_fraction"]
            cells = [(label, f"{values[key]:.2%}") for label, key in (
                ("Precision", "precision"), ("Recall", "recall"), ("F1", "f1_score"),
                ("mAP@50", "mAP50"), ("mAP@50-95", "mAP50_95"),
            )]
            subtitle = (
                f"Official test split | {settings['images']:,} images | {settings['input_size']} px. "
                f"Precision, recall and F1 at confidence {settings['operating_confidence']:.2f} "
                f"and IoU {settings['operating_matching_iou']:.2f}. "
                f"mAP uses prediction cutoff {settings['confidence']:g}."
            )
        except (OSError, KeyError, TypeError, ValueError):
            st.info("Saved DUT results unavailable for the installed checkpoint.")
            return
        for column, (label, value) in zip(st.columns(len(cells)), cells):
            column.metric(label, value)
        st.caption(subtitle)
        st.caption("Saved dataset evaluation. Live inference confidence and speed benchmarks are reported separately.")


def render_run_comparison():
    """Render comparison configuration and execution."""
    st.markdown("### 🏁 Run Model Comparison")

    # Get available models
    models_data = api_request("GET", "/models")
    models = (
    models_data.get('models', [])
    if isinstance(models_data, dict)
    else models_data if isinstance(models_data, list) else []
)

    if not models:
        st.warning("No models available. Please check API connection.")
        return

    setup, registry = st.columns([1, 1], gap="small")
    with setup, st.container(border=True, key="comparison_settings"):
        panel_heading("Evaluation Setup")
        model_options = {m["id"]: f"{m['name']} - {model_training_label(m)}" for m in models
                         if m.get("checkpoint_available", True)}
        dataset_source = st.selectbox("Dataset", ["DUT Anti-UAV (official test)", "Custom local dataset"])
        if dataset_source == "DUT Anti-UAV (official test)":
            dataset_name, dataset_split = "dut_anti_uav", "test"
            evaluation_models = [model_id for model_id in model_options if model_id == "drone_yolo11n"]
            st.caption("Drone YOLO11 Nano is the verified compatible model for DUT. "
                       "Use Quick Benchmark below to compare inference speed across other models.")
        else:
            dataset_name = st.text_input("Dataset Name").strip()
            dataset_split = st.selectbox("Split", ["test", "val", "train"])
            evaluation_models = list(model_options)

        selected_models = st.multiselect(
            "Models",
            options=evaluation_models,
            format_func=model_options.__getitem__,
            default=["drone_yolo11n"] if "drone_yolo11n" in evaluation_models else [],
            key=f"evaluation_models_{dataset_source}",
        )

        job_name = st.text_input("Job Name (optional)")
        if st.button("Start evaluation", type="primary", disabled=not selected_models or not dataset_name):
            with st.spinner("Submitting evaluation..."):
                job_id = run_comparison_job(selected_models, dataset_name, dataset_split, job_name)
            if job_id:
                st.success(f"Evaluation submitted. Job ID: {job_id}")
                st.info("Open Results and select the new job. Evaluation takes several minutes on CPU.")

    with registry, st.container(border=True):
        panel_heading("Registered Checkpoints")
        st.dataframe([{
            "Model": model["name"],
            "Training": model_training_label(model),
            "Weights": model.get("weights_path") or "Not configured",
            "Status": "Available" if model.get("checkpoint_available") else "Unavailable (checkpoint missing)",
        } for model in models], hide_index=True, width="stretch")
        st.caption("Drone YOLO11 Nano is the only drone-trained checkpoint verified in this registry.")

    with st.expander("Quick Benchmark (Inference Speed Only)"):
        st.caption("Controlled speed test. Live camera throughput and labelled accuracy are separate measurements.")
        benchmark_models = st.multiselect(
            "Models for Benchmark",
            options=list(model_options.keys()),
            format_func=lambda x: model_options[x],
            default=list(model_options)[:4],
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
        if response.status_code == 400:
            st.error(response.json().get("detail", "Invalid evaluation request."))
            return None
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
    st.plotly_chart(fig, width="stretch")

    # Bar chart for latency
    fig = px.bar(
        df, x='Model', y='Mean (ms)', color='Type',
        title="Mean Inference Time (ms)",
        text='Mean (ms)',
    )
    fig.update_traces(texttemplate='%{text:.1f}', textposition='outside')
    st.plotly_chart(fig, width="stretch")

    # Detailed table
    st.dataframe(df, width="stretch", hide_index=True)


@st.fragment(run_every=10)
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
    status = result.get("status", "Unknown")
    st.caption(f"Status: {status}")
    if status in {"RUNNING", "QUEUED", "PENDING", "queued"}:
        st.info("Evaluation in progress. This panel refreshes every 10 seconds. "
                "The full DUT test split takes several minutes on CPU. Keep the API running.")
        return
    models = result.get("models", [])

    if not models:
        st.warning("No model results available")
        return

    for row in models:
        if "error" in row:
            message = row["error"]
            if message.startswith("Labelled COCO split missing:"):
                message = "Dataset missing. Start a new evaluation with DUT Anti-UAV (official test)."
            st.warning(f"{row.get('model_name', 'Evaluation')}: {message}")
    measured = [row for row in models if row.get("evaluation", {}).get("source") == "local_coco_v1"]
    if not measured:
        st.info("Not evaluated")
        return
    fields = {"Model": "model_name", "Precision": "precision", "Recall": "recall",
              "F1": "f1_score", "mAP@50": "mAP50", "mAP@50-95": "mAP50_95"}
    st.dataframe([{label: row.get(key) for label, key in fields.items()} for row in measured],
                 hide_index=True)
    chart_data = pd.DataFrame([{
        "Model": row["model_name"], "Precision": row.get("precision"),
        "Recall": row.get("recall"), "mAP@50": row.get("mAP50"),
    } for row in measured]).set_index("Model").dropna(axis=1, how="all")
    if not chart_data.empty:
        st.bar_chart(chart_data, stack=False, height=240)
    st.caption("Job metrics use the confidence cutoff in its evaluation conditions. "
               "Use the saved DUT panel above for the 0.25 operating point.")
    with st.expander("Evaluation conditions"):
        st.json({row["model_id"]: row["evaluation"] for row in measured})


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
            'Best Model': j.get('best_model_id') or 'N/A',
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

    st.dataframe(df, width="stretch", hide_index=True)

    # Actions
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🔄 Refresh"):
            st.rerun()
    with col2:
        if st.button("🗑️ Clear History"):
            st.warning("Clear history functionality not implemented")