import unittest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.routes.image_assessment import router


class ImageAssessmentTests(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(router, prefix="/api/v1/image-assessment")
        self.client = TestClient(app)
        self.payload = {
            "model_id": "drone_yolo11n",
            "detections": [{"class_name": "drone", "confidence": 0.91},
                           {"class_name": "airplane", "confidence": 0.99}],
        }

    def assess(self, **overrides):
        response = self.client.post("/api/v1/image-assessment/image", json={**self.payload, **overrides})
        self.assertEqual(response.status_code, 200)
        return response.json()

    def test_partial_context_stays_insufficient(self):
        result = self.assess(restricted_area="restricted")
        self.assertEqual(result["status"], "Insufficient Information")
        self.assertEqual(result["highest_detection_confidence"], 0.91)
        self.assertEqual(result["drone_count"], 1)

    def test_review_is_based_on_context(self):
        flagged = self.assess(restricted_area="restricted", authorization="unauthorized")
        cleared = self.assess(restricted_area="restricted", authorization="authorized")
        self.assertEqual(flagged["status"], "Operator Review Required")
        self.assertEqual(cleared["status"], "No Conflict Reported")
        self.assertEqual(flagged["highest_detection_confidence"], cleared["highest_detection_confidence"])

    def test_no_detection_or_unsupported_model_stays_insufficient(self):
        for overrides in ({"model_id": "yolo11s"}, {"detections": []}):
            result = self.assess(restricted_area="restricted", authorization="unauthorized", **overrides)
            self.assertEqual(result["status"], "Insufficient Information")
            self.assertIsNone(result["highest_detection_confidence"])

    def test_invalid_confidence_rejected(self):
        response = self.client.post("/api/v1/image-assessment/image", json={
            **self.payload, "detections": [{"class_name": "drone", "confidence": 1.5}],
        })
        self.assertEqual(response.status_code, 422)
