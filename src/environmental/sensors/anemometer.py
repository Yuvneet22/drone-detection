"""
Anemometer Wind Speed Sensor Interface
Measures wind speed via GPIO pulse counting.
"""
import time
import logging
import threading
from typing import Optional, Dict, Any
from dataclasses import dataclass
from abc import ABC, abstractmethod
from collections import deque

from src.utils.config import get_config
from src.utils.logging import get_logger


logger = get_logger(__name__)


@dataclass
class AnemometerReading:
    """Anemometer sensor reading."""
    wind_speed_ms: float
    wind_speed_kmh: float
    wind_speed_knots: float
    pulse_count: int
    timestamp: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            'wind_speed_ms': self.wind_speed_ms,
            'wind_speed_kmh': self.wind_speed_kmh,
            'wind_speed_knots': self.wind_speed_knots,
            'pulse_count': self.pulse_count,
            'timestamp': self.timestamp,
        }


class AnemometerBase(ABC):
    """Abstract base class for Anemometer interface."""

    @abstractmethod
    def read(self) -> AnemometerReading:
        pass

    @abstractmethod
    def start(self) -> bool:
        pass

    @abstractmethod
    def stop(self) -> bool:
        pass

    @abstractmethod
    def is_available(self) -> bool:
        pass

    @abstractmethod
    def calibrate(self, reference_speed: float, duration: int = 60) -> bool:
        pass


class AnemometerMock(AnemometerBase):
    """Mock Anemometer for testing and development."""

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self._base_wind = self.config.get('base_wind_speed', 2.0)  # m/s
        self._gust_factor = self.config.get('gust_factor', 0.3)
        self._noise_level = self.config.get('noise_level', 0.5)
        self._running = False
        self._pulse_count = 0
        self._last_read_time = time.time()
        logger.info("Anemometer Mock initialized")

    def start(self) -> bool:
        self._running = True
        self._pulse_count = 0
        self._last_read_time = time.time()
        logger.info("Anemometer Mock started")
        return True

    def stop(self) -> bool:
        self._running = False
        logger.info("Anemometer Mock stopped")
        return True

    def read(self) -> AnemometerReading:
        import random

        current_time = time.time()
        dt = current_time - self._last_read_time
        self._last_read_time = current_time

        # Simulate wind with gusts
        base_speed = self._base_wind + random.uniform(-self._noise_level, self._noise_level)
        gust = random.random() < 0.1  # 10% chance of gust
        if gust:
            base_speed *= (1 + self._gust_factor)

        wind_speed = max(0, base_speed)

        # Calculate pulses based on wind speed
        # Typical anemometer: 2 pulses per revolution, radius ~5cm
        # Circumference = 2 * pi * 0.05 = 0.314 m
        # Revolutions per second = wind_speed / circumference
        # Pulses per second = revolutions * pulses_per_rev
        radius = self.config.get('radius_m', 0.05)
        pulses_per_rev = self.config.get('pulses_per_revolution', 2)
        circumference = 2 * 3.14159 * radius
        pulses_per_second = (wind_speed / circumference) * pulses_per_rev
        pulses = int(pulses_per_second * dt + random.uniform(-0.5, 0.5))

        self._pulse_count += max(0, pulses)

        return AnemometerReading(
            wind_speed_ms=wind_speed,
            wind_speed_kmh=wind_speed * 3.6,
            wind_speed_knots=wind_speed * 1.944,
            pulse_count=self._pulse_count,
            timestamp=current_time,
        )

    def is_available(self) -> bool:
        return True

    def calibrate(self, reference_speed: float, duration: int = 60) -> bool:
        logger.info(f"Anemometer Mock calibrated with reference speed {reference_speed} m/s")
        return True


class AnemometerHardware(AnemometerBase):
    """Real Anemometer hardware interface using GPIO."""

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self.gpio_pin = self.config.get('gpio_pin', 4)
        self.pulses_per_revolution = self.config.get('pulses_per_revolution', 2)
        self.radius_m = self.config.get('radius_m', 0.05)
        self.calibration_factor = self.config.get('calibration_factor', 1.0)
        self.update_interval = self.config.get('update_interval', 2)

        self._pulse_count = 0
        self._last_pulse_count = 0
        self._last_read_time = time.time()
        self._running = False
        self._lock = threading.Lock()
        self._gpio = None
        self._callback_thread = None
        self._initialize()

    def _initialize(self) -> None:
        """Initialize GPIO for pulse counting."""
        try:
            # Try RPi.GPIO first
            import RPi.GPIO as GPIO
            self._gpio = GPIO
            GPIO.setmode(GPIO.BCM)
            GPIO.setup(self.gpio_pin, GPIO.IN, pull_up_down=GPIO.PUD_UP)
            GPIO.add_event_detect(self.gpio_pin, GPIO.FALLING, callback=self._pulse_callback, bouncetime=5)
            logger.info(f"Anemometer initialized on GPIO {self.gpio_pin} (RPi.GPIO)")

        except ImportError:
            try:
                # Try gpiozero
                from gpiozero import DigitalInputDevice
                self._sensor = DigitalInputDevice(self.gpio_pin, pull_up=True)
                self._sensor.when_activated = self._pulse_callback
                logger.info(f"Anemometer initialized on GPIO {self.gpio_pin} (gpiozero)")

            except ImportError:
                logger.error("Neither RPi.GPIO nor gpiozero available for anemometer")
                self._gpio = None
            except Exception as e:
                logger.error(f"Failed to initialize anemometer via gpiozero: {e}")
        except Exception as e:
            logger.error(f"Failed to initialize anemometer: {e}")

    def _pulse_callback(self, *args) -> None:
        """Callback for pulse detection."""
        with self._lock:
            self._pulse_count += 1

    def start(self) -> bool:
        if self._gpio is None and not hasattr(self, '_sensor'):
            return False

        self._running = True
        self._pulse_count = 0
        self._last_pulse_count = 0
        self._last_read_time = time.time()
        logger.info("Anemometer hardware started")
        return True

    def stop(self) -> bool:
        self._running = False
        if self._gpio is not None:
            try:
                import RPi.GPIO as GPIO
                GPIO.remove_event_detect(self.gpio_pin)
            except:
                pass
        logger.info("Anemometer hardware stopped")
        return True

    def read(self) -> AnemometerReading:
        if not self._running:
            raise RuntimeError("Anemometer not started")

        current_time = time.time()
        dt = current_time - self._last_read_time

        with self._lock:
            pulse_delta = self._pulse_count - self._last_pulse_count
            self._last_pulse_count = self._pulse_count
            total_pulses = self._pulse_count

        # Calculate wind speed
        # Speed = (pulses / pulses_per_rev) * circumference / time
        circumference = 2 * 3.14159 * self.radius_m
        revolutions = pulse_delta / self.pulses_per_revolution
        wind_speed = (revolutions * circumference) / dt if dt > 0 else 0
        wind_speed *= self.calibration_factor

        self._last_read_time = current_time

        return AnemometerReading(
            wind_speed_ms=max(0, wind_speed),
            wind_speed_kmh=max(0, wind_speed) * 3.6,
            wind_speed_knots=max(0, wind_speed) * 1.944,
            pulse_count=total_pulses,
            timestamp=current_time,
        )

    def is_available(self) -> bool:
        return self._gpio is not None or hasattr(self, '_sensor')

    def calibrate(self, reference_speed: float, duration: int = 60) -> bool:
        """Calibrate against known reference wind speed."""
        if not self._running:
            self.start()

        logger.info(f"Calibrating anemometer for {duration}s at reference speed {reference_speed} m/s")

        pulse_counts = []
        start_time = time.time()

        while time.time() - start_time < duration:
            time.sleep(1)
            reading = self.read()
            pulse_counts.append(reading.pulse_count)

        if len(pulse_counts) < 2:
            return False

        # Calculate average pulses per second
        total_pulses = pulse_counts[-1] - pulse_counts[0]
        actual_duration = duration
        pulses_per_second = total_pulses / actual_duration

        # Expected pulses per second at reference speed
        circumference = 2 * 3.14159 * self.radius_m
        expected_rev_per_sec = reference_speed / circumference
        expected_pulses_per_sec = expected_rev_per_sec * self.pulses_per_revolution

        # Calculate calibration factor
        if pulses_per_second > 0:
            self.calibration_factor = expected_pulses_per_sec / pulses_per_second
            logger.info(f"Anemometer calibrated: factor = {self.calibration_factor:.4f}")
            return True

        return False


def create_anemometer(config: Optional[Dict] = None, mock: bool = False) -> AnemometerBase:
    """Factory function to create Anemometer instance."""
    if config is None:
        config = get_config().load_config("sensors.yaml", "environmental").get('sensors', {}).get('anemometer', {})

    if mock or config.get('simulation_mode', True):
        return AnemometerMock(config)
    else:
        return AnemometerHardware(config)