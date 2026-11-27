import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import unittest
from unittest.mock import patch

import httpx
from sqlalchemy import text
from fastapi import FastAPI

from src.api.routes import detection, health
from src.utils.database import DatabaseManager, Detection, MediaType, ModelType


class VideoResponsivenessTests(unittest.IsolatedAsyncioTestCase):
    async def test_health_and_progress_respond_while_video_worker_is_busy(self):
        app = FastAPI()
        app.include_router(health.router)
        app.include_router(detection.router, prefix="/detect")
        release = Event()
        entered = Event()
        capture = SimpleNamespace(
            isOpened=lambda: True,
            get=lambda prop: 1,
            release=lambda: None,
        )

        def load_detector(model_id):
            entered.set()
            if not release.wait(timeout=3):
                raise RuntimeError("API did not respond while model loading was blocked")
            raise RuntimeError("Injected model failure")

        with TemporaryDirectory() as directory, patch.object(
            detection, "Path", side_effect=lambda path: Path(directory) if path == "data/temp" else Path(path)
        ), patch.object(detection, "_video_jobs", {}), patch.object(
            detection.cv2, "VideoCapture", return_value=capture
        ), patch.object(detection, "get_detector", side_effect=load_detector):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                upload = asyncio.create_task(client.post(
                    "/detect/video", files={"file": ("sample.mp4", b"test", "video/mp4")},
                ))
                try:
                    self.assertTrue(await asyncio.to_thread(entered.wait, 1))
                    self.assertFalse(upload.done())
                    response = await asyncio.wait_for(client.get("/health"), 1)
                    self.assertEqual(response.status_code, 200)
                    with detection._video_jobs_lock:
                        job_id = next(iter(detection._video_jobs))
                    url = f"/detect/results/{job_id}"
                    progress = await client.get(url, params={"include_results": False})
                    self.assertEqual(progress.json()["status"], "running")
                    self.assertEqual(progress.json()["total_frames"], 1)
                finally:
                    release.set()
                    await upload

                self.assertEqual(upload.result().json()["status"], "queued")
                final = await client.get(url, params={"include_results": False})
                self.assertEqual(final.json()["status"], "failed")
                self.assertEqual(final.json()["error"], "Injected model failure")


class VideoDatabaseTests(unittest.TestCase):
    def test_other_session_close_does_not_rollback_video_write(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "video.db"
            manager = DatabaseManager(f"sqlite:///{path.as_posix()}")
            try:
                with manager.engine.begin() as connection:
                    connection.execute(text("CREATE TABLE test_frames (frame_number INTEGER)"))
                with manager.get_session_sync() as writer:
                    writer.execute(text("INSERT INTO test_frames VALUES (1)"))
                    with manager.get_session_sync() as other:
                        other.execute(text("SELECT 1"))
                    writer.commit()
                with manager.get_session_sync() as reader:
                    self.assertEqual(reader.execute(text("SELECT COUNT(*) FROM test_frames")).scalar_one(), 1)
            finally:
                manager.engine.dispose()


    def test_recent_events_exclude_empty_frames_and_filter_persisted_job(self):
        manager = DatabaseManager("sqlite://")
        self.addCleanup(manager.engine.dispose)
        manager.create_tables()
        first, other = str(uuid4()), str(uuid4())
        with manager.get_session_sync() as session:
            for job, frame, count in ((first, 0, 1), (first, 5, 0), (other, 0, 2)):
                session.add(Detection(
                    media_type=MediaType.VIDEO, source_path=f"data/temp/{job}.mp4",
                    frame_number=frame, model_id="drone_yolo11n", model_type=ModelType.YOLO,
                    num_detections=count,
                ))
            session.commit()
        with patch.object(detection, "get_db_manager", return_value=manager):
            overall = detection.get_detection_results("latest")["results"]
            filtered = detection.get_detection_results("latest", job_id=first)["results"]
        self.assertEqual({item["job_id"] for item in overall}, {first, other})
        self.assertEqual([(item["job_id"], item["frame_number"]) for item in filtered], [(first, 0)])

    def test_annotations_draw_actual_boxes_and_leave_empty_frame_unchanged(self):
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        detection._draw_video_boxes(frame, [])
        self.assertFalse(frame.any())
        box = SimpleNamespace(x_min=15, x_max=40, y_min=25, y_max=50,
                              class_name="drone", confidence=0.87)
        detection._draw_video_boxes(frame, [box])
        self.assertTrue(frame[25, 30].any())
        self.assertTrue(frame[:24].any())
        self.assertFalse(frame[35, 30].any())
