"""
Environmental Sensor Manager
Coordinates all environmental sensors and provides unified interface.
"""
import json
import time
import logging
import threading
from typing import Optional, Dict, Any, List, Callable
from dataclasses import dataclass, field
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

from src.environmental.sensors.bme280 import BME280Base, BME280Mock, create_bme280, BME280Reading
from src.environmental.sensors.mpu6050 import MPU6050Base, MPU6050Mock, create_mpu6050, MPU6050Reading
from src.environmental.sensors.anemometer import AnemometerBase, AnemometerMock, create_anemometer, AnemometerReading
from src.environmental.risk.risk_calculator import RiskAssessment, create_risk_calculator
from src.utils.config import get_config
from src.utils.logging import get_logger
from src.utils.database import EnvironmentalReading, get_db_manager


logger = get_logger(__name__)


@dataclass
class EnvironmentalData:
    """Complete environmental data snapshot."""
    timestamp: float
    datetime: str
    bme280: Optional[BME280Reading] = None
    mpu6050: Optional[MPU6050Reading] = None
    anemometer: Optional[AnemometerReading] = None
    risk_score: Optional[float] = None
    risk_level: Optional[str] = None
    assessment: Optional[RiskAssessment] = None
    sensor_sources: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        result = {
            'timestamp': self.timestamp,
            'datetime': self.datetime,
        }

        if self.bme280:
            result['temperature_c'] = self.bme280.temperature_c
            result['pressure_hpa'] = self.bme280.pressure_hpa
            result['humidity_percent'] = self.bme280.humidity_percent

        if self.mpu6050:
            result['vibration_g'] = self.mpu6050.vibration_magnitude

        if self.anemometer:
            result['wind_speed_ms'] = self.anemometer.wind_speed_ms

        if self.risk_score is not None:
            result['risk_score'] = self.risk_score
        if self.risk_level is not None:
            result['risk_level'] = self.risk_level

        return result

    def to_db_record(self) -> EnvironmentalReading:
        """Convert to database record."""
        record = EnvironmentalReading(
            timestamp=datetime.fromtimestamp(self.timestamp),
        )

        values = self.to_dict()
        for key in ("temperature_c", "pressure_hpa", "humidity_percent", "vibration_g",
                    "wind_speed_ms", "risk_score", "risk_level"):
            setattr(record, key, values.get(key))
        if self.sensor_sources:
            record.raw_data = json.dumps({"sensor_sources": self.sensor_sources})

        return record


class SensorManager:
    """Manages all environmental sensors."""

    def __init__(self, config: Optional[Dict] = None, mock: bool = False):
        self.config = config or get_config().load_config("sensors.yaml", "environmental")
        self.mock = mock or self.config.get('hardware', {}).get('simulation_mode', True)

        self._risk_calculator = create_risk_calculator(self.config)

        # Initialize sensors
        self.bme280: Optional[BME280Base] = None
        self.mpu6050: Optional[MPU6050Base] = None
        self.anemometer: Optional[AnemometerBase] = None

        # Monitoring state
        self._running = False
        self._monitor_thread: Optional[threading.Thread] = None
        self._callbacks: List[Callable[[EnvironmentalData], None]] = []
        self._lock = threading.Lock()

        # Data buffer
        self._data_buffer: List[EnvironmentalData] = []
        self._max_buffer_size = 1000

        # Database
        self._db_manager = get_db_manager()

        # Initialize sensors
        self._initialize_sensors()

    def _initialize_sensors(self) -> None:
        """Initialize all sensors."""
        sensors_config = self.config.get('sensors', {})

        # BME280
        bme280_config = sensors_config.get('bme280', {})
        if bme280_config.get('enabled', True):
            try:
                self.bme280 = create_bme280(bme280_config, mock=self.mock)
                if self.bme280.is_available():
                    logger.info("BME280 sensor initialized successfully")
                else:
                    logger.warning("BME280 sensor not available")
                    self.bme280 = None
            except Exception as e:
                logger.error(f"Failed to initialize BME280: {e}")
                self.bme280 = None

        # MPU6050
        mpu6050_config = sensors_config.get('mpu6050', {})
        if mpu6050_config.get('enabled', True):
            try:
                self.mpu6050 = create_mpu6050(mpu6050_config, mock=self.mock)
                if self.mpu6050.is_available():
                    logger.info("MPU6050 sensor initialized successfully")
                else:
                    logger.warning("MPU6050 sensor not available")
                    self.mpu6050 = None
            except Exception as e:
                logger.error(f"Failed to initialize MPU6050: {e}")
                self.mpu6050 = None

        # Anemometer
        anemometer_config = sensors_config.get('anemometer', {})
        if anemometer_config.get('enabled', True):
            try:
                self.anemometer = create_anemometer(anemometer_config, mock=self.mock)
                if self.anemometer.is_available():
                    logger.info("Anemometer sensor initialized successfully")
                else:
                    logger.warning("Anemometer sensor not available")
                    self.anemometer = None
            except Exception as e:
                logger.error(f"Failed to initialize Anemometer: {e}")
                self.anemometer = None

    def start_monitoring(self, interval: float = 1.0) -> bool:
        """Start continuous environmental monitoring."""
        if self._running:
            logger.warning("Monitoring already running")
            return True

        # Start anemometer if available
        if self.anemometer:
            self.anemometer.start()

        self._running = True
        self._monitor_thread = threading.Thread(
            target=self._monitoring_loop,
            args=(interval,),
            daemon=True
        )
        self._monitor_thread.start()

        logger.info(f"Environmental monitoring started (interval: {interval}s)")
        return True

    def stop_monitoring(self) -> bool:
        """Stop environmental monitoring."""
        if not self._running:
            return True

        self._running = False

        if self._monitor_thread:
            self._monitor_thread.join(timeout=5)

        # Stop anemometer
        if self.anemometer:
            self.anemometer.stop()

        logger.info("Environmental monitoring stopped")
        return True

    def _monitoring_loop(self, interval: float) -> None:
        """Main monitoring loop."""
        while self._running:
            start_time = time.time()

            try:
                data = self.read_all()

                # Store in buffer
                with self._lock:
                    self._data_buffer.append(data)
                    if len(self._data_buffer) > self._max_buffer_size:
                        self._data_buffer.pop(0)

                # Store in database
                self._store_in_database(data)

                # Notify callbacks
                for callback in self._callbacks:
                    try:
                        callback(data)
                    except Exception as e:
                        logger.error(f"Callback error: {e}")

            except Exception as e:
                logger.error(f"Monitoring loop error: {e}")

            # Sleep to maintain interval
            elapsed = time.time() - start_time
            sleep_time = max(0, interval - elapsed)
            if sleep_time > 0:
                time.sleep(sleep_time)

    def read_all(self) -> EnvironmentalData:
        """Read all sensors and return combined data."""
        timestamp = time.time()
        dt = datetime.fromtimestamp(timestamp).isoformat()

        data = EnvironmentalData(timestamp=timestamp, datetime=dt)

        # Read BME280
        if self.bme280:
            try:
                data.bme280 = self.bme280.read()
            except Exception as e:
                logger.error(f"BME280 read error: {e}")

        # Read MPU6050
        if self.mpu6050:
            try:
                data.mpu6050 = self.mpu6050.read()
            except Exception as e:
                logger.error(f"MPU6050 read error: {e}")

        # Read Anemometer
        if self.anemometer:
            try:
                data.anemometer = self.anemometer.read()
            except Exception as e:
                logger.error(f"Anemometer read error: {e}")

        for name, sensor, mock_type in (
            ("bme280", self.bme280, BME280Mock),
            ("mpu6050", self.mpu6050, MPU6050Mock),
            ("anemometer", self.anemometer, AnemometerMock),
        ):
            if getattr(data, name) is not None:
                data.sensor_sources[name] = "mock" if isinstance(sensor, mock_type) else "hardware"

        data.assessment = self._risk_calculator.assess_from_data(data.to_dict())
        data.assessment.timestamp = data.timestamp
        data.risk_score = data.assessment.overall_score
        level = data.assessment.overall_level
        data.risk_level = level.value if level else None
        return data

    def _store_in_database(self, data: EnvironmentalData) -> None:
        """Store environmental data in database."""
        try:
            with self._db_manager.get_session_sync() as session:
                session.add(data.to_db_record())
                session.commit()
        except Exception as e:
            logger.error(f"Database storage error: {e}")

    def register_callback(self, callback: Callable[[EnvironmentalData], None]) -> None:
        """Register a callback for new environmental data."""
        self._callbacks.append(callback)

    def unregister_callback(self, callback: Callable[[EnvironmentalData], None]) -> None:
        """Unregister a callback."""
        if callback in self._callbacks:
            self._callbacks.remove(callback)

    def get_latest(self) -> Optional[EnvironmentalData]:
        """Get the latest environmental data."""
        with self._lock:
            if self._data_buffer:
                return self._data_buffer[-1]
        return None

    def get_history(self, count: int = 100) -> List[EnvironmentalData]:
        """Get recent environmental data history."""
        with self._lock:
            return self._data_buffer[-count:]

    def calibrate_all(self) -> Dict[str, bool]:
        """Calibrate all sensors."""
        results = {}

        if self.bme280:
            results['bme280'] = self.bme280.calibrate()

        if self.mpu6050:
            results['mpu6050'] = self.mpu6050.calibrate()

        if self.anemometer:
            results['anemometer'] = self.anemometer.calibrate(
                self.config.get('calibration', {}).get('reference_wind_speed', 5.0)
            )

        return results

    def get_sensor_status(self) -> Dict[str, Any]:
        """Get status of all sensors."""
        return {
            'bme280': {
                'available': self.bme280 is not None and self.bme280.is_available(),
                'type': 'mock' if isinstance(self.bme280, BME280Mock) else 'hardware' if self.bme280 else 'unavailable',
            },
            'mpu6050': {
                'available': self.mpu6050 is not None and self.mpu6050.is_available(),
                'type': 'mock' if isinstance(self.mpu6050, MPU6050Mock) else 'hardware' if self.mpu6050 else 'unavailable',
            },
            'anemometer': {
                'available': self.anemometer is not None and self.anemometer.is_available(),
                'type': 'mock' if isinstance(self.anemometer, AnemometerMock) else 'hardware' if self.anemometer else 'unavailable',
            },
            'monitoring': self._running,
        }

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop_monitoring()


# Global sensor manager instance
_sensor_manager: Optional[SensorManager] = None


def get_sensor_manager() -> SensorManager:
    """Get global sensor manager instance."""
    global _sensor_manager
    if _sensor_manager is None:
        _sensor_manager = SensorManager()
    return _sensor_manager


def init_sensor_manager(config: Optional[Dict] = None, mock: bool = False) -> SensorManager:
    """Initialize global sensor manager."""
    global _sensor_manager
    _sensor_manager = SensorManager(config, mock)
    return _sensor_manager