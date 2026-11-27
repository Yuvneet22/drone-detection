import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.api.routes import comparison
from src.utils.database import Base, ModelComparison, ModelMetrics


class ComparisonTests(TestCase):
    def setUp(self):
        engine = create_engine("sqlite://")
        self.addCleanup(engine.dispose)
        Base.metadata.create_all(engine)
        self.session = sessionmaker(bind=engine)
        patcher = patch.object(comparison, "get_db_manager",
                               return_value=SimpleNamespace(get_session_sync=self.session))
        patcher.start()
        self.addCleanup(patcher.stop)

    def create_job(self, rows=None):
        with self.session() as db:
            job = ModelComparison(job_name="test", dataset_name="drone_test", models_json="[]",
                                  status="COMPLETED" if rows else "RUNNING",
                                  results_json=json.dumps(rows) if rows else None)
            db.add(job)
            db.commit()
            return job.id

    def test_legacy_metrics_hidden_without_mutation(self):
        job = self.create_job([{"model_id": "demo", "model_name": "Demo", "mAP50": 0.85}])
        result = asyncio.run(comparison.get_comparison_results(str(job)))
        self.assertEqual(result.status, "NOT_EVALUATED")
        self.assertNotIn("mAP50", result.models[0])
        self.assertEqual(asyncio.run(comparison.get_comparison_metrics(job)), {"metrics": []})
        with self.session() as db:
            self.assertIn("0.85", db.get(ModelComparison, job).results_json)

    def test_all_failed_and_partial_persist_correctly(self):
        models = [{"id": k, "name": k, "type": "yolo", "weights": k + ".pt"} for k in ("one", "two")]
        success = {"mAP50": 0.5, "predictions": [],
                   "evaluation": {"source": "local_coco_v1", "split": "test"}}
        for responses, status, n in (
            ([ValueError("missing"), ValueError("missing")], "FAILED", 0),
            ([success.copy(), ValueError("missing")], "PARTIAL", 1),
        ):
            job = self.create_job()
            with patch("src.detection.evaluation.evaluate_checkpoint", side_effect=responses):
                asyncio.run(comparison.run_comparison_job(job, "test", models, "drone_test", "test"))
            with self.session() as db:
                self.assertEqual(db.get(ModelComparison, job).status, status)
                self.assertEqual(db.query(ModelMetrics).filter_by(comparison_id=job).count(), n)
