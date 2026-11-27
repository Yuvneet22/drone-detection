"""
Detection page for Streamlit app.
"""
import hashlib
import streamlit as st
import requests
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import io
import os
import time
from typing import Dict, Any, List

from src.streamlit_app.components.operations import panel_heading
from src.streamlit_app.components.sidebar import api_request, get_detection_config


API_BASE_URL = "http://127.0.0.1:8000/api/v1"


def render():
    """Render the detection page."""
    st.markdown('<h1 class="main-header">Detection</h1>', unsafe_allow_html=True)

    st.caption("Analyze images, uploaded video, or a connected camera.")

    # Get detection config from the operator session
    config = get_detection_config()

    # Tabs for different input types
    tab1, tab2, tab3 = st.tabs(["Image Detection", "Video Detection", "Webcam (Live)"])

    with tab1:
        render_image_detection(config)

    with tab2:
        render_video_detection(config)

    with tab3:
        render_live_stream(config)


def render_image_detection(config: Dict[str, Any]):
    """Render image detection interface."""
    controls, workspace = st.columns([1, 2.5], gap="medium")
    result = None
    image = None
    with controls:
        with st.container(border=True, key="image_detection_setup"):
            panel_heading("Image Input & Settings")
            # File uploader
            uploaded_file = st.file_uploader(
                "Upload an image",
                type=['jpg', 'jpeg', 'png', 'bmp', 'tiff', 'tif'],
                help="Supported formats: JPG, PNG, BMP, TIFF"
            )

            # Detection parameters
            conf_thres = st.slider(
                "Confidence Threshold",
                0.0, 1.0, config['conf_thres'], 0.05,
                key="img_conf"
            )
            iou_thres = st.slider(
                "IoU Threshold",
                0.0, 1.0, config['iou_thres'], 0.05,
                key="img_iou"
            )
            max_det = st.number_input(
                "Max Detections",
                1, 1000, config['max_det'],
                key="img_max_det"
            )

        if uploaded_file is not None:
            fingerprint = hashlib.sha256(uploaded_file.getvalue()).hexdigest()
            try:
                image = Image.open(uploaded_file).convert("RGB")
            except OSError:
                st.error("This image could not be read. Choose a supported image file.")
                return
            saved = st.session_state.get("image_detection_result")
            if saved and saved["image"] == fingerprint:
                result = saved["response"]

            # Run detection button
            if st.button("Run Detection", type="primary", width="stretch"):
                with st.spinner("Running detection..."):
                    result = run_image_detection(
                        uploaded_file,
                        conf_thres,
                        iou_thres,
                        max_det,
                    )
                if result:
                    st.session_state.image_detection_result = {"image": fingerprint, "response": result}
                else:
                    st.session_state.pop("image_detection_result", None)
        else:
            st.session_state.pop("image_detection_result", None)

    with workspace:
        if result:
            display_detection_results(result, image)
            render_image_assessment(result)
        elif image is not None:
            original, preview = st.columns(2)
            with original, st.container(border=True):
                panel_heading("Original Image")
                st.image(image, width="stretch")
            with preview, st.container(border=True):
                panel_heading("Detected Image")
                st.info("Run detection to generate the annotated image.")
        else:
            with st.container(border=True):
                st.markdown("#### Image preview")
                st.info("Upload an image to compare the original and detection result.")


def render_image_assessment(result: Dict[str, Any]):
    """Review an image result with operator-supplied location and authorization context."""
    with st.container(border=True, key="image_assessment"):
        panel_heading("Image-Based Drone Threat Assessment")
        st.caption("Operator review based on one image and reported context.")
        token = result.get("job_id") or result.get("timestamp", "latest")
        area, authorization = st.columns(2)
        restricted = area.selectbox("Restricted-area status", ["Unknown", "Restricted", "Unrestricted"],
                                    key=f"image_area_{token}")
        authorized = authorization.selectbox("Authorization", ["Unknown", "Authorized", "Unauthorized"],
                                             key=f"image_auth_{token}")
        payload = {
            "model_id": result.get("model_id") or "Unknown",
            "detections": [{"class_name": row["class_name"], "confidence": row["confidence"]}
                           for row in result.get("detections", [])],
            "restricted_area": restricted.lower(),
            "authorization": authorized.lower(),
        }
        if st.button("Assess image context", key=f"assess_image_{token}"):
            assessment = api_request("POST", "/image-assessment/image", json=payload)
            st.session_state.image_context_assessment = (token, payload, assessment)
        saved = st.session_state.get("image_context_assessment")
        if not saved or saved[:2] != (token, payload) or not saved[2]:
            return
        assessment = saved[2]
        show_status = {
            "Insufficient Information": st.info,
            "Operator Review Required": st.warning,
            "No Conflict Reported": st.info,
        }.get(assessment["status"], st.info)
        show_status(f"{assessment['status']} - {assessment['reason']}")
        confidence = assessment["highest_detection_confidence"]
        count, score = st.columns(2)
        count.metric("Drone predictions", assessment["drone_count"])
        score.metric("Highest detection confidence", f"{confidence:.1%}" if confidence is not None else "Unavailable")
        st.table([{"Factor": key, "Value": value} for key, value in assessment["factors"].items()])
        with st.expander("Limitations", expanded=True):
            for limitation in assessment["limitations"]:
                st.markdown(f"- {limitation}")


def run_image_detection(
    uploaded_file,
    conf_thres: float,
    iou_thres: float,
    max_det: int,
) -> Dict[str, Any]:
    """Run image detection via API."""
    data = {
        "conf_thres": conf_thres,
        "iou_thres": iou_thres,
        "max_det": max_det,
    }

    try:
        response = requests.post(
            f"{API_BASE_URL}/detect/image",
            files={"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)},
            data=data,
            timeout=30,
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        detail = e.response.text if e.response is not None else str(e)
        st.error(f"Detection failed: {detail}")
        return None


def display_detection_results(result: Dict[str, Any], original_image: Image.Image):
    """Display detection results with bounding boxes."""
    detections = result.get('detections', [])

    original, annotated = st.columns(2)
    with original, st.container(border=True):
        panel_heading("Original Image")
        st.image(original_image, width="stretch")
    with annotated, st.container(border=True):
        panel_heading("Detected Image")
        annotated_image = draw_bounding_boxes(original_image, detections) if detections else original_image
        preview = io.BytesIO()
        annotated_image.save(preview, format="PNG")
        st.session_state.latest_detection_preview = preview.getvalue()
        caption = None if detections else "No detections"
        st.image(annotated_image, caption=caption, width="stretch")

    details, summary = st.columns([1.6, 1], gap="medium")
    with details, st.container(border=True):
        panel_heading("Detection Results")
        if detections:
            rows = [
                {
                    "Class": item["class_name"],
                    "Confidence": item["confidence"],
                    "Box (x1, y1, x2, y2) px": str(tuple(item["bbox_absolute"])),
                }
                for item in detections
            ]
            st.dataframe(
                rows, hide_index=True,
                column_config={"Confidence": st.column_config.NumberColumn(format="%.3f")},
            )
        else:
            st.info("No detections to list.")
    with summary, st.container(border=True):
        panel_heading("Detection Summary")
        st.dataframe([
            {"Metric": "Detections", "Value": str(result.get("num_detections", len(detections)))},
            {"Metric": "Model used", "Value": result.get("model_id") or "Unavailable"},
            {"Metric": "Highest confidence", "Value": f"{result.get('max_confidence', 0):.2f}"},
            {"Metric": "Mean confidence", "Value": f"{result.get('avg_confidence', 0):.2f}"},
            {"Metric": "Inference time", "Value": f"{result.get('inference_time_ms', 0):.1f} ms"},
        ], hide_index=True)


def draw_bounding_boxes(image: Image.Image, detections: List[Dict]) -> Image.Image:
    """Draw bounding boxes on image."""
    img_array = np.array(image)

    # Colors for different classes
    colors = {
        'drone': (0, 255, 0),
        'uav': (0, 255, 0),
    }
    default_color = (255, 0, 0)

    h, w = img_array.shape[:2]

    for det in detections:
        bbox = det['bbox_absolute']
        x_min, y_min, x_max, y_max = bbox

        # Ensure coordinates are within image bounds
        x_min = max(0, min(x_min, w - 1))
        y_min = max(0, min(y_min, h - 1))
        x_max = max(0, min(x_max, w))
        y_max = max(0, min(y_max, h))

        class_name = det['class_name']
        confidence = det['confidence']
        color = colors.get(class_name.lower(), default_color)

        # Draw rectangle
        cv2.rectangle(img_array, (x_min, y_min), (x_max, y_max), color, 2)

        # Draw label
        label = f"{class_name}: {confidence:.2f}"
        label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        cv2.rectangle(
            img_array,
            (x_min, y_min - label_size[1] - 10),
            (x_min + label_size[0], y_min),
            color,
            -1,
        )
        cv2.putText(
            img_array, label,
            (x_min, y_min - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2
        )

    return Image.fromarray(img_array)


def render_video_detection(config: Dict[str, Any]):
    """Render video detection interface."""
    with st.container(border=True, key="video_controls"):
        panel_heading("Video Input")
        upload_col, settings_col = st.columns([2, 1], gap="small")
        with upload_col:
            uploaded_file = st.file_uploader(
                "Upload a video",
                type=["mp4", "avi", "mov", "mkv", "webm"],
                help="Supported formats: MP4, AVI, MOV, MKV, WebM",
            )
        if uploaded_file is not None:
            st.session_state.video_source = (uploaded_file.name, uploaded_file.type, uploaded_file.getvalue())
        source = st.session_state.get("video_source")
        sample_rate = settings_col.number_input(
            "Process every N frames", 1, 30, 1, key="vid_sample",
            help="Every frame stays in the output. Only sampled frames receive inference and boxes.",
        )
        if source and uploaded_file is None:
            upload_col.caption(f"Retained upload: {source[0]}")
        if settings_col.button("Start Video Detection", type="primary", disabled=source is None, width="stretch"):
            with st.spinner("Uploading video..."):
                job_id = start_video_detection(source, config["conf_thres"],
                                               config["iou_thres"], config["max_det"], sample_rate)
            if job_id:
                st.session_state.video_detection_job = job_id
                st.session_state.pop("video_detection_terminal", None)
                st.session_state.pop("video_annotated_bytes", None)
                st.session_state.video_job_source = source

    render_video_comparison(source, st.session_state.get("video_detection_job"))


@st.fragment(run_every=1)
def render_video_comparison(source, job_id):
    """Update the result and its progress without rerunning upload controls."""
    job_source = st.session_state.get("video_job_source") if job_id else None
    original = job_source or source
    with st.container(key="video_comparison"):
        st.markdown("""
        <style>
        .st-key-video_comparison video {
            width: 100%;
            aspect-ratio: 16 / 9;
            object-fit: contain;
            background: #0b1013;
        }
        @media (max-width: 600px) {
            .st-key-video_comparison [data-testid="stHorizontalBlock"] {
                flex-wrap: wrap;
            }
            .st-key-video_comparison [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
                flex: 1 0 100% !important;
                min-width: 0 !important;
            }
        }
        </style>
        """, unsafe_allow_html=True)
        left, right = st.columns(2, gap="small")
        with left, st.container(border=True):
            panel_heading("Original Video")
            if original:
                st.video(original[2], width="stretch")
            else:
                st.caption("Upload a video to preview it.")
        with right, st.container(border=True):
            panel_heading("Annotated Detection Video")
            output = st.container()
            if not job_id:
                output.caption("Start detection to generate the annotated video.")
    if job_id:
        if original:
            st.caption(f"Video job for {original[0]}")
        render_video_progress(job_id, output)


def render_video_progress(job_id: str, output):
    """Read job status and render metrics below the matched players."""
    job = st.session_state.get("video_detection_terminal")
    if not job or job["job_id"] != job_id:
        try:
            response = requests.get(
                f"{API_BASE_URL}/detect/results/{job_id}",
                params={"include_results": False},
                timeout=3,
            )
            if response.status_code == 404:
                st.warning("Video job status is unavailable. The API may have restarted.")
                return
            response.raise_for_status()
            job = response.json()
        except requests.exceptions.RequestException:
            st.warning("Could not read video progress. Retrying automatically.")
            return
        if job["status"] in {"completed", "failed"}:
            st.session_state.video_detection_terminal = job

    status = job["status"]
    processed = job["processed_frames"]
    if status == "failed":
        output.error(f"Video failed after {processed} analyzed frames. {job['error']}")
        return
    if status == "queued":
        output.info("Video queued")
        return
    decoded = job["decoded_frames"]
    total = job["total_frames"]
    drones = job["drone_detections"]
    frames_with_drones = job["frames_with_drones"]
    coverage = f"{100 * frames_with_drones / processed:.1f}%" if processed else "Pending"
    detected_col, analyzed_col, coverage_col = st.columns(3, gap="small")
    detected_col.metric("Frames with drone detections", frames_with_drones)
    analyzed_col.metric("Frames analyzed", processed)
    coverage_col.metric("Detection coverage (%)", coverage,
                        help="Percentage of analyzed frames containing at least one drone detection.")
    st.caption(f"Unique drones: Not tracked | Drone bounding-box instances: {drones} (across analyzed frames)")
    st.caption(f"{decoded} frames decoded | Sampling: every {job['sample_rate']} frame(s)")
    if job.get("warning"):
        st.warning(job["warning"])
    if status == "running":
        if total:
            st.progress(min(decoded / total, 1.0), text=f"{decoded}/{total} frames read | {processed} analyzed")
        else:
            st.info("Processing video")
        try:
            preview = requests.get(f"{API_BASE_URL}/detect/video/{job_id}/preview", timeout=2)
            if preview.ok:
                output.image(preview.content, caption="Latest analyzed frame", width="stretch")
        except requests.exceptions.RequestException:
            pass
    elif status == "completed":
        st.success(f"Video completed. {processed} frames processed.")
        if not drones:
            st.info("No drones detected in the analyzed frames at the selected confidence threshold.")
        if job.get("annotated_ready"):
            with output:
                show_annotated_video(job_id)


def show_annotated_video(job_id: str):
    data = st.session_state.get("video_annotated_bytes")
    if data is None:
        try:
            response = requests.get(f"{API_BASE_URL}/detect/video/{job_id}/annotated", timeout=60)
            response.raise_for_status()
            data = response.content
            st.session_state.video_annotated_bytes = data
        except requests.exceptions.RequestException:
            st.warning("Could not fetch the annotated MP4. Retrying automatically.")
            return
    st.video(data, width="stretch")
    st.download_button("Download annotated MP4", data, file_name=f"{job_id}-annotated.mp4",
                       mime="video/mp4", on_click="ignore")


def start_video_detection(
    source,
    conf_thres: float,
    iou_thres: float,
    max_det: int,
    sample_rate: int,
) -> str:
    """Start video detection job."""
    try:
        response = requests.post(
            f"{API_BASE_URL}/detect/video",
            files={"file": (source[0], source[2], source[1])},
            data={
                "conf_thres": conf_thres,
                "iou_thres": iou_thres,
                "max_det": max_det,
                "sample_rate": sample_rate,
            },
            timeout=60,
        )
        response.raise_for_status()
        return response.json().get('job_id')
    except requests.exceptions.RequestException as e:
        st.error(f"Failed to start video detection: {str(e)}")
        return None


def render_live_stream(config: Dict[str, Any]):
    """Render live stream detection interface."""
    st.markdown("### 📹 Live Stream Detection")
    st.caption(
        "Uses the camera attached to this computer and sends frames to the local detection API "
        "at about 4 frames per second."
    )

    if "live_camera" not in st.session_state:
        st.session_state.live_camera = None
    if "live_active" not in st.session_state:
        st.session_state.live_active = False

    settings = st.columns(4)
    with settings[0]:
        camera_index = st.number_input(
            "Camera index", min_value=0, max_value=10, value=0, step=1, key="live_camera_index"
        )
    with settings[1]:
        conf_thres = st.slider(
            "Confidence", 0.0, 1.0, config['conf_thres'], 0.05, key="live_conf"
        )
    with settings[2]:
        iou_thres = st.slider(
            "IoU", 0.0, 1.0, config['iou_thres'], 0.05, key="live_iou"
        )
    with settings[3]:
        max_det = st.number_input(
            "Max detections", 1, 100, 20, key="live_max_det"
        )

    if not st.session_state.live_active and st.button(
        "▶️ Start Live Detection", type="primary", key="start_live_detection"
    ):
        try:
            response = requests.get(f"{API_BASE_URL}/health", timeout=2)
            response.raise_for_status()
        except requests.exceptions.RequestException as exc:
            st.error(f"Detection API is not available at {API_BASE_URL}: {exc}")
            return

        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        camera = cv2.VideoCapture(int(camera_index), backend)
        if not camera.isOpened():
            camera.release()
            st.error(
                f"Could not open camera {camera_index}. Close other apps using the camera "
                "or try another camera index."
            )
            return

        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        st.session_state.live_camera = camera
        st.session_state.live_active = True
        st.session_state.live_error = None
        st.rerun()

    if not st.session_state.live_active:
        st.info("Start live detection to open your camera and run drone inference.")
        return

    @st.fragment(run_every=0.25, key="live_detection_feed")
    def render_live_frame():
        camera = st.session_state.get("live_camera")
        if camera is None or not st.session_state.get("live_active", False):
            return

        if st.button("⏹️ Stop Live Detection", key="stop_live_detection"):
            _release_live_camera()
            st.rerun()

        ok, frame = camera.read()
        if not ok:
            _release_live_camera()
            st.error("The camera stopped returning frames. Restart live detection to try again.")
            st.rerun()

        if frame.shape[1] > 960:
            height = round(frame.shape[0] * 960 / frame.shape[1])
            frame = cv2.resize(frame, (960, height), interpolation=cv2.INTER_AREA)

        encoded_ok, encoded_frame = cv2.imencode(
            ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80]
        )
        if not encoded_ok:
            st.error("Could not encode the camera frame.")
            return

        try:
            response = requests.post(
                f"{API_BASE_URL}/detect/frame",
                files={"file": ("camera.jpg", encoded_frame.tobytes(), "image/jpeg")},
                data={
                    "conf_thres": conf_thres,
                    "iou_thres": iou_thres,
                    "max_det": max_det,
                },
                timeout=15,
            )
            response.raise_for_status()
            result = response.json()
        except requests.exceptions.RequestException as exc:
            detail = exc.response.text if exc.response is not None else str(exc)
            st.session_state.live_error = f"Live detection request failed: {detail}"
            _release_live_camera()
            st.rerun()

        detections = result.get("detections", [])
        for detection in detections:
            x_min, y_min, x_max, y_max = detection["bbox_absolute"]
            confidence = detection["confidence"]
            label = f"{detection['class_name']} {confidence:.0%}"
            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
            cv2.putText(
                frame,
                label,
                (x_min, max(20, y_min - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

        video_col, stats_col = st.columns([3, 1])
        with video_col:
            st.image(
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                caption="Live camera feed",
                width="stretch",
            )
        with stats_col:
            st.metric("Detections", result.get("num_detections", 0))
            st.metric("Inference", f"{result.get('inference_time_ms', 0):.0f} ms")
            if detections:
                for detection in detections:
                    st.write(
                        f"**{detection['class_name']}** "
                        f"{detection['confidence']:.0%}"
                    )
            else:
                st.info("No drone detected in this frame.")

    if st.session_state.get("live_error"):
        st.error(st.session_state.live_error)
    else:
        render_live_frame()


def _release_live_camera() -> None:
    """Release the active camera and reset live detection state."""
    camera = st.session_state.get("live_camera")
    if camera is not None:
        camera.release()
    st.session_state.live_camera = None
    st.session_state.live_active = False


if __name__ == "__main__":
    render()