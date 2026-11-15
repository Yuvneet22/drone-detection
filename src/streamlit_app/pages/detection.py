"""
Detection page for Streamlit app.
"""
import streamlit as st
import requests
import cv2
import numpy as np
from PIL import Image
import io
import os
import time
from typing import Dict, Any, List

from src.streamlit_app.components.sidebar import api_request, get_detection_config


API_BASE_URL = "http://127.0.0.1:8000/api/v1"


def render():
    """Render the detection page."""
    st.markdown('<h1 class="main-header">🎯 Drone Detection</h1>', unsafe_allow_html=True)

    # Get detection config from sidebar
    config = get_detection_config()

    # Tabs for different input types
    tab1, tab2, tab3 = st.tabs(["📷 Image", "🎬 Video", "📹 Live Stream"])

    with tab1:
        render_image_detection(config)

    with tab2:
        render_video_detection(config)

    with tab3:
        render_live_stream(config)


def render_image_detection(config: Dict[str, Any]):
    """Render image detection interface."""
    st.markdown("### 📷 Image Detection")

    # File uploader
    uploaded_file = st.file_uploader(
        "Upload an image",
        type=['jpg', 'jpeg', 'png', 'bmp', 'tiff', 'tif'],
        help="Supported formats: JPG, PNG, BMP, TIFF"
    )

    # Detection parameters
    col1, col2, col3 = st.columns(3)
    with col1:
        conf_thres = st.slider(
            "Confidence Threshold",
            0.0, 1.0, config['conf_thres'], 0.05,
            key="img_conf"
        )
    with col2:
        iou_thres = st.slider(
            "IoU Threshold",
            0.0, 1.0, config['iou_thres'], 0.05,
            key="img_iou"
        )
    with col3:
        max_det = st.number_input(
            "Max Detections",
            1, 1000, config['max_det'],
            key="img_max_det"
        )

    if uploaded_file is not None:
        # Display original image
        image = Image.open(uploaded_file)
        st.image(image, caption="Original Image", use_column_width=True)

        # Run detection button
        if st.button("🔍 Detect Drones", type="primary"):
            with st.spinner("Running detection..."):
                result = run_image_detection(
                    uploaded_file,
                    conf_thres,
                    iou_thres,
                    max_det,
                )

            if result:
                display_detection_results(result, image)


def run_image_detection(
    uploaded_file,
    conf_thres: float,
    iou_thres: float,
    max_det: int,
) -> Dict[str, Any]:
    """Run image detection via API."""
    files = {"file": uploaded_file.getvalue()}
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

    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Detections", result.get('num_detections', 0))
    with col2:
        st.metric("Max Confidence", f"{result.get('max_confidence', 0):.2f}")
    with col3:
        st.metric("Avg Confidence", f"{result.get('avg_confidence', 0):.2f}")
    with col4:
        st.metric("Inference Time", f"{result.get('inference_time_ms', 0):.1f} ms")

    # Draw bounding boxes on image
    if detections:
        annotated_image = draw_bounding_boxes(original_image, detections)
        st.image(annotated_image, caption="Detection Results", use_column_width=True)

        # Detection details table
        st.markdown("#### Detection Details")
        df = pd.DataFrame([
            {
                'Class': d['class_name'],
                'Confidence': f"{d['confidence']:.3f}",
                'BBox (x,y,w,h)': f"{d['bbox_normalized'][0]:.3f}, {d['bbox_normalized'][1]:.3f}, {d['bbox_normalized'][2]:.3f}, {d['bbox_normalized'][3]:.3f}",
            }
            for d in detections
        ])
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info("No drones detected")
        st.image(original_image, caption="No Detections", use_column_width=True)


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
    st.markdown("### 🎬 Video Detection")

    uploaded_file = st.file_uploader(
        "Upload a video",
        type=['mp4', 'avi', 'mov', 'mkv', 'webm'],
        help="Supported formats: MP4, AVI, MOV, MKV, WebM"
    )

    if uploaded_file is not None:
        st.video(uploaded_file)

        col1, col2 = st.columns(2)
        with col1:
            sample_rate = st.number_input(
                "Sample Rate (process every N frames)",
                1, 30, 1,
                key="vid_sample"
            )
        with col2:
            st.info(f"Video will be processed asynchronously. Check results via job ID.")

        if st.button("🚀 Start Video Detection", type="primary"):
            with st.spinner("Uploading video..."):
                job_id = start_video_detection(
                    uploaded_file,
                    config['conf_thres'],
                    config['iou_thres'],
                    config['max_det'],
                    sample_rate,
                )

            if job_id:
                st.success(f"Video detection started! Job ID: {job_id}")
                st.info("Use the 'Results' section to check progress.")


def start_video_detection(
    uploaded_file,
    conf_thres: float,
    iou_thres: float,
    max_det: int,
    sample_rate: int,
) -> str:
    """Start video detection job."""
    try:
        response = requests.post(
            f"{API_BASE_URL}/detect/video",
            files={"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)},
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
                use_container_width=True,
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


import pandas as pd


if __name__ == "__main__":
    render()