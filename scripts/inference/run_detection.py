#!/usr/bin/env python3
"""
Live Camera Drone Detection Script
Real-time drone detection from webcam/camera feed with on-screen visualization.
"""

import argparse
import sys
import time
import cv2
import numpy as np
from pathlib import Path
from typing import Optional, List
import threading
import queue

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from src.detection.base import ModelFactory, DetectionResult
from src.utils.config import get_config
from src.utils.logging import setup_logging, get_logger


class LiveDetector:
    """Real-time drone detection from camera feed."""

    def __init__(
        self,
        model_type: str = "yolo",
        model_name: str = "yolo11n",
        weights_path: Optional[str] = None,
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        device: str = "auto",
        input_size: tuple = (640, 640),
    ):
        self.model_type = model_type
        self.model_name = model_name
        self.weights_path = weights_path
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        self.device = device
        self.input_size = input_size

        self.detector = None
        self.running = False
        self.frame_queue = queue.Queue(maxsize=2)
        self.result_queue = queue.Queue(maxsize=2)

        # Visualization settings
        self.show_fps = True
        self.show_conf = True
        self.box_thickness = 2
        self.font_scale = 0.6
        self.colors = {
            'drone': (0, 255, 0),
            'default': (255, 0, 0),
        }

        # Performance tracking
        self.fps_history = []
        self.inference_times = []
        self.frame_count = 0

        self.logger = get_logger(__name__)

    def initialize(self):
        """Initialize the detector model."""
        config = get_config()
        model_config = config.get_model_config(self.model_name)

        # Override config with CLI args
        model_config['conf_thres'] = self.conf_thres
        model_config['iou_thres'] = self.iou_thres
        model_config['device'] = self.device
        model_config['imgsz'] = self.input_size[0]

        self.logger.info(f"Initializing {self.model_type} ({self.model_name})...")
        self.detector = ModelFactory.create(self.model_type, self.model_name, model_config)

        if self.weights_path:
            self.logger.info(f"Loading weights from {self.weights_path}")
            self.detector.load_model(self.weights_path)
        else:
            self.logger.info("Loading default pretrained weights")
            self.detector.load_model()

        self.logger.info("Model initialized successfully")

    def _capture_frames(self, camera_id: int, width: int, height: int, fps: int):
        """Frame capture thread."""
        cap = cv2.VideoCapture(camera_id)

        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = cap.get(cv2.CAP_PROP_FPS)

        self.logger.info(f"Camera opened: {actual_width}x{actual_height} @ {actual_fps:.1f} FPS")

        while self.running:
            ret, frame = cap.read()
            if not ret:
                self.logger.warning("Failed to read frame")
                time.sleep(0.01)
                continue

            # Non-blocking queue put (drop old frames if queue full)
            try:
                self.frame_queue.put_nowait(frame)
            except queue.Full:
                try:
                    self.frame_queue.get_nowait()
                    self.frame_queue.put_nowait(frame)
                except queue.Empty:
                    pass

        cap.release()

    def _inference_loop(self):
        """Inference thread."""
        while self.running:
            try:
                frame = self.frame_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            start_time = time.perf_counter()

            # Run detection
            result = self.detector.predict(
                frame,
                conf_thres=self.conf_thres,
                iou_thres=self.iou_thres
            )

            inference_time = (time.perf_counter() - start_time) * 1000

            # Non-blocking queue put
            try:
                self.result_queue.put_nowait((frame, result, inference_time))
            except queue.Full:
                try:
                    self.result_queue.get_nowait()
                    self.result_queue.put_nowait((frame, result, inference_time))
                except queue.Empty:
                    pass

    def _draw_detections(self, frame: np.ndarray, result: DetectionResult) -> np.ndarray:
        """Draw detection boxes and labels on frame."""
        annotated = frame.copy()

        for det in result.detections:
            color = self.colors.get(det.class_name, self.colors['default'])

            # Draw bounding box
            cv2.rectangle(
                annotated,
                (det.x_min, det.y_min),
                (det.x_max, det.y_max),
                color,
                self.box_thickness
            )

            # Prepare label
            if self.show_conf:
                label = f"{det.class_name}: {det.confidence:.2f}"
            else:
                label = det.class_name

            # Draw label background
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, self.font_scale, 2)
            cv2.rectangle(
                annotated,
                (det.x_min, det.y_min - h - 8),
                (det.x_min + w, det.y_min),
                color,
                -1
            )

            # Draw label text
            cv2.putText(
                annotated,
                label,
                (det.x_min, det.y_min - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                self.font_scale,
                (255, 255, 255),
                2
            )

        return annotated

    def _draw_hud(self, frame: np.ndarray, inference_time: float, fps: float) -> np.ndarray:
        """Draw heads-up display with performance info."""
        h, w = frame.shape[:2]

        # FPS counter
        if self.show_fps:
            fps_text = f"FPS: {fps:.1f} | Inference: {inference_time:.1f}ms"
            cv2.putText(
                frame,
                fps_text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

        # Model info
        model_text = f"Model: {self.model_type}/{self.model_name}"
        cv2.putText(
            frame,
            model_text,
            (10, h - 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

        # Threshold info
        thresh_text = f"Conf: {self.conf_thres:.2f} | IoU: {self.iou_thres:.2f}"
        cv2.putText(
            frame,
            thresh_text,
            (10, h - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

        # Detection count
        det_count = len(getattr(self, '_last_result', None).detections) if hasattr(self, '_last_result') else 0
        count_text = f"Detections: {det_count}"
        cv2.putText(
            frame,
            count_text,
            (w - 200, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        return frame

    def run(
        self,
        camera_id: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        output_path: Optional[str] = None,
        save_frames_dir: Optional[str] = None,
        mirror: bool = True,
        fullscreen: bool = False,
    ):
        """Run live detection."""
        self.running = True

        # Initialize model
        self.initialize()

        # Setup video writer if output path provided
        video_writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            self.logger.info(f"Recording to {output_path}")

        # Setup frame save directory
        if save_frames_dir:
            save_dir = Path(save_frames_dir)
            save_dir.mkdir(parents=True, exist_ok=True)

        # Start capture thread
        capture_thread = threading.Thread(
            target=self._capture_frames,
            args=(camera_id, width, height, fps),
            daemon=True
        )
        capture_thread.start()

        # Start inference thread
        inference_thread = threading.Thread(
            target=self._inference_loop,
            daemon=True
        )
        inference_thread.start()

        # Window setup
        window_name = "Drone Detection - Live"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        if fullscreen:
            cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        else:
            cv2.resizeWindow(window_name, width, height)

        self.logger.info("Starting live detection. Press 'q' to quit, 's' to save frame, 'f' for fullscreen")

        # Performance tracking
        fps_start = time.time()
        fps_counter = 0
        current_fps = 0

        try:
            while self.running:
                try:
                    frame, result, inference_time = self.result_queue.get(timeout=1.0)
                except queue.Empty:
                    continue

                self._last_result = result

                # Mirror frame (for webcam)
                if mirror:
                    frame = cv2.flip(frame, 1)
                    # Also flip detection coordinates
                    for det in result.detections:
                        x_min = width - det.x_max
                        x_max = width - det.x_min
                        det.x_min, det.x_max = x_min, x_max

                # Draw detections
                annotated = self._draw_detections(frame, result)

                # Calculate FPS
                fps_counter += 1
                if time.time() - fps_start >= 1.0:
                    current_fps = fps_counter / (time.time() - fps_start)
                    fps_counter = 0
                    fps_start = time.time()

                # Draw HUD
                annotated = self._draw_hud(annotated, inference_time, current_fps)

                # Write to video file
                if video_writer:
                    video_writer.write(annotated)

                # Show frame
                cv2.imshow(window_name, annotated)

                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    # Save frame
                    timestamp = time.strftime("%Y%m%d_%H%M%S")
                    filename = f"detection_{timestamp}.jpg"
                    if save_frames_dir:
                        filepath = Path(save_frames_dir) / filename
                    else:
                        filepath = Path.cwd() / filename
                    cv2.imwrite(str(filepath), annotated)
                    self.logger.info(f"Saved frame to {filepath}")
                elif key == ord('f'):
                    # Toggle fullscreen
                    fullscreen = not fullscreen
                    cv2.setWindowProperty(
                        window_name,
                        cv2.WND_PROP_FULLSCREEN,
                        cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL
                    )
                elif key == ord('+'):
                    # Increase confidence threshold
                    self.conf_thres = min(0.95, self.conf_thres + 0.05)
                    self.logger.info(f"Confidence threshold: {self.conf_thres:.2f}")
                elif key == ord('-'):
                    # Decrease confidence threshold
                    self.conf_thres = max(0.05, self.conf_thres - 0.05)
                    self.logger.info(f"Confidence threshold: {self.conf_thres:.2f}")
                elif key == ord('r'):
                    # Reset thresholds
                    self.conf_thres = 0.25
                    self.iou_thres = 0.45
                    self.logger.info("Thresholds reset to defaults")

        except KeyboardInterrupt:
            pass
        finally:
            self.running = False
            capture_thread.join(timeout=2)
            inference_thread.join(timeout=2)

            if video_writer:
                video_writer.release()

            cv2.destroyAllWindows()
            self.logger.info("Live detection stopped")


def list_cameras():
    """List available cameras."""
    print("Scanning for cameras...")
    available = []
    for i in range(10):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                h, w = frame.shape[:2]
                fps = cap.get(cv2.CAP_PROP_FPS)
                available.append((i, w, h, fps))
                print(f"  Camera {i}: {w}x{h} @ {fps:.1f} FPS")
            cap.release()

    if not available:
        print("  No cameras found!")
    return available


def main():
    parser = argparse.ArgumentParser(
        description="Live Camera Drone Detection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic live detection with default YOLO11n
  python run_detection.py

  # Use specific camera and model
  python run_detection.py --camera 1 --model yolo11s --weights models/yolo/weights/best.pt

  # Record output video
  python run_detection.py --output detection_record.mp4

  # Save detection frames
  python run_detection.py --save-frames captures/

  # List available cameras
  python run_detection.py --list-cameras

  # High resolution
  python run_detection.py --width 1920 --height 1080 --fps 30

Hotkeys during live detection:
  q - Quit
  s - Save current frame
  f - Toggle fullscreen
  + - Increase confidence threshold
  - Decrease confidence threshold
  r - Reset thresholds to defaults
"""
    )

    # Model arguments
    parser.add_argument("--model", type=str, default="yolo11n",
                       choices=["yolo11n", "yolo11s", "yolo11m", "yolo11l", "yolo11x",
                                "faster_rcnn_r50", "faster_rcnn_r101",
                                "ssd_vgg16", "ssd_vgg19",
                                "retinanet_r50", "retinanet_r101"],
                       help="Model to use for detection")
    parser.add_argument("--weights", type=str, default=None,
                       help="Path to custom model weights")
    parser.add_argument("--conf", type=float, default=0.25,
                       help="Confidence threshold (0-1)")
    parser.add_argument("--iou", type=float, default=0.45,
                       help="IoU threshold for NMS (0-1)")

    # Camera arguments
    parser.add_argument("--camera", type=int, default=0,
                       help="Camera device ID")
    parser.add_argument("--width", type=int, default=1280,
                       help="Camera frame width")
    parser.add_argument("--height", type=int, default=720,
                       help="Camera frame height")
    parser.add_argument("--fps", type=int, default=30,
                       help="Camera FPS")
    parser.add_argument("--no-mirror", action="store_true",
                       help="Disable horizontal mirroring")
    parser.add_argument("--fullscreen", action="store_true",
                       help="Start in fullscreen mode")
    parser.add_argument("--list-cameras", action="store_true",
                       help="List available cameras and exit")

    # Output arguments
    parser.add_argument("--output", type=str, default=None,
                       help="Output video file path (MP4)")
    parser.add_argument("--save-frames", type=str, default=None,
                       help="Directory to save detection frames")

    # Device/Performance
    parser.add_argument("--device", type=str, default="auto",
                       choices=["auto", "cpu", "cuda", "mps"],
                       help="Inference device")
    parser.add_argument("--input-size", type=int, default=640,
                       help="Model input size (square)")

    # Logging
    parser.add_argument("--log-level", type=str, default="INFO",
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                       help="Logging level")
    parser.add_argument("--log-file", type=str, default=None,
                       help="Log file path")

    args = parser.parse_args()

    # Setup logging
    setup_logging(log_file=args.log_file, level=args.log_level)
    logger = get_logger(__name__)

    # List cameras and exit
    if args.list_cameras:
        list_cameras()
        return

    # Determine model type from model name
    model_name = args.model.lower()
    if model_name.startswith("yolo"):
        model_type = "yolo"
    elif model_name.startswith("faster_rcnn"):
        model_type = "faster_rcnn"
    elif model_name.startswith("ssd"):
        model_type = "ssd"
    elif model_name.startswith("retinanet"):
        model_type = "retinanet"
    else:
        model_type = "yolo"

    logger.info("=" * 60)
    logger.info("Live Drone Detection Starting")
    logger.info("=" * 60)
    logger.info(f"Model: {model_type}/{model_name}")
    logger.info(f"Camera: {args.camera} ({args.width}x{args.height} @ {args.fps} FPS)")
    logger.info(f"Thresholds: conf={args.conf}, iou={args.iou}")
    logger.info(f"Device: {args.device}")

    # Create and run detector
    detector = LiveDetector(
        model_type=model_type,
        model_name=model_name,
        weights_path=args.weights,
        conf_thres=args.conf,
        iou_thres=args.iou,
        device=args.device,
        input_size=(args.input_size, args.input_size),
    )

    detector.run(
        camera_id=args.camera,
        width=args.width,
        height=args.height,
        fps=args.fps,
        output_path=args.output,
        save_frames_dir=args.save_frames,
        mirror=not args.no_mirror,
        fullscreen=args.fullscreen,
    )


if __name__ == "__main__":
    main()