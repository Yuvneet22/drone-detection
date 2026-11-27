import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.api.routes.risk import get_current_risk, get_risk_history
from src.environmental.sensors.sensor_manager import SensorManager
from src.utils.database import Base, EnvironmentalReading


class RiskPersistenceTests(unittest.TestCase):
    def setUp(self):
        engine = create_engine("sqlite://")
        self.addCleanup(engine.dispose)
        Base.metadata.create_all(engine)
        self.session = sessionmaker(bind=engine)
        with patch("src.environmental.sensors.sensor_manager.get_db_manager",
                   return_value=SimpleNamespace(get_session_sync=self.session)):
            self.manager = SensorManager(mock=True)

    def test_sample_temperature_provenance_and_history(self):
        manager = self.manager
        with patch.object(manager.bme280, "read", return_value=SimpleNamespace(
            temperature_c=20, pressure_hpa=950, humidity_percent=50,
        )), patch.object(manager.mpu6050, "read", return_value=SimpleNamespace(
            temperature_c=90, vibration_magnitude=0,
        )), patch.object(manager.anemometer, "read", return_value=SimpleNamespace(wind_speed_ms=0)):
            sample = manager.read_all()

        self.assertEqual(sample.to_dict()["temperature_c"], 20)
        self.assertEqual(sample.risk_score, 0.0)
        self.assertEqual(sample.risk_level, "NORMAL")
        self.assertEqual(sample.assessment.timestamp, sample.timestamp)
        manager._store_in_database(sample)
        with patch("src.api.routes.risk.get_sensor_manager", return_value=SimpleNamespace(get_latest=lambda: sample)):
            current = asyncio.run(get_current_risk())
        with self.session() as session:
            saved = session.query(EnvironmentalReading).one()
            history = asyncio.run(get_risk_history(hours=1, limit=10, db=session))
            self.assertEqual(saved.temperature_c, 20)
            self.assertEqual(saved.risk_score, current.overall_score)
            self.assertEqual(json.loads(saved.raw_data)["sensor_sources"], current.sensor_sources)
        self.assertEqual(history.count, 1)
        self.assertEqual(history.assessments[0]["risk_level"], "NORMAL")
        self.assertEqual(history.assessments[0]["sensor_sources"],
                         {"bme280": "mock", "mpu6050": "mock", "anemometer": "mock"})

    def test_missing_ambient_temperature_does_not_use_imu_temperature(self):
        manager = self.manager
        with patch.object(manager.bme280, "read", side_effect=RuntimeError("offline")), patch.object(
            manager.mpu6050, "read", return_value=SimpleNamespace(temperature_c=90, vibration_magnitude=0),
        ), patch.object(manager.anemometer, "read", return_value=SimpleNamespace(wind_speed_ms=25)):
            sample = manager.read_all()
        self.assertNotIn("temperature_c", sample.to_dict())
        self.assertIn("temperature", sample.assessment.unavailable_parameters)
        self.assertIsNone(sample.risk_score)
        manager._store_in_database(sample)
        with self.session() as session:
            history = asyncio.run(get_risk_history(hours=1, limit=10, db=session))
        self.assertEqual(history.count, 1)
        self.assertIsNone(history.assessments[0]["risk_score"])
        self.assertEqual(history.assessments[0]["risk_level"], "CRITICAL")
