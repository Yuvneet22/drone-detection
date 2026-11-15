"""
MPU6050 Accelerometer/Gyroscope Sensor Interface
Measures vibration and motion via I2C.
"""
import time
import logging
import math
from typing import Optional, Dict, Any, Tuple
from dataclasses import dataclass
from abc import ABC, abstractmethod

from src.utils.config import get_config
from src.utils.logging import get_logger


logger = get_logger(__name__)


@dataclass
class MPU6050Reading:
    """MPU6050 sensor reading."""
    # Acceleration (g)
    accel_x: float
    accel_y: float
    accel_z: float
    # Gyroscope (deg/s)
    gyro_x: float
    gyro_y: float
    gyro_z: float
    # Temperature (C)
    temperature_c: float
    # Derived
    vibration_magnitude: float  # Total vibration in g
    timestamp: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            'accel_x': self.accel_x,
            'accel_y': self.accel_y,
            'accel_z': self.accel_z,
            'gyro_x': self.gyro_x,
            'gyro_y': self.gyro_y,
            'gyro_z': self.gyro_z,
            'temperature_c': self.temperature_c,
            'vibration_magnitude': self.vibration_magnitude,
            'timestamp': self.timestamp,
        }


class MPU6050Base(ABC):
    """Abstract base class for MPU6050 interface."""

    @abstractmethod
    def read(self) -> MPU6050Reading:
        pass

    @abstractmethod
    def calibrate(self, samples: int = 1000) -> bool:
        pass

    @abstractmethod
    def is_available(self) -> bool:
        pass

    @abstractmethod
    def get_offsets(self) -> Dict[str, float]:
        pass


class MPU6050Mock(MPU6050Base):
    """Mock MPU6050 for testing and development."""

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self._base_vibration = self.config.get('base_vibration', 0.1)
        self._noise_level = self.config.get('noise_level', 0.05)
        self._initialized = True
        self._offsets = {
            'accel_x': 0.0, 'accel_y': 0.0, 'accel_z': 0.0,
            'gyro_x': 0.0, 'gyro_y': 0.0, 'gyro_z': 0.0,
        }
        logger.info("MPU6050 Mock initialized")

    def read(self) -> MPU6050Reading:
        import random

        # Simulate small vibrations
        accel_x = random.uniform(-self._noise_level, self._noise_level)
        accel_y = random.uniform(-self._noise_level, self._noise_level)
        accel_z = 1.0 + random.uniform(-self._noise_level, self._noise_level)  # Gravity

        gyro_x = random.uniform(-0.5, 0.5)
        gyro_y = random.uniform(-0.5, 0.5)
        gyro_z = random.uniform(-0.5, 0.5)

        temperature = 25.0 + random.uniform(-0.5, 0.5)

        # Calculate vibration magnitude (subtract gravity)
        vibration = math.sqrt(accel_x**2 + accel_y**2 + (accel_z - 1.0)**2)

        return MPU6050Reading(
            accel_x=accel_x,
            accel_y=accel_y,
            accel_z=accel_z,
            gyro_x=gyro_x,
            gyro_y=gyro_y,
            gyro_z=gyro_z,
            temperature_c=temperature,
            vibration_magnitude=vibration,
            timestamp=time.time(),
        )

    def calibrate(self, samples: int = 1000) -> bool:
        logger.info(f"MPU6050 Mock calibration completed with {samples} samples")
        return True

    def is_available(self) -> bool:
        return self._initialized

    def get_offsets(self) -> Dict[str, float]:
        return self._offsets.copy()


class MPU6050Hardware(MPU6050Base):
    """Real MPU6050 hardware interface."""

    # Register addresses
    REG_PWR_MGMT_1 = 0x6B
    REG_ACCEL_CONFIG = 0x1C
    REG_GYRO_CONFIG = 0x1B
    REG_CONFIG = 0x1A
    REG_ACCEL_XOUT_H = 0x3B
    REG_TEMP_OUT_H = 0x41
    REG_GYRO_XOUT_H = 0x43
    REG_WHO_AM_I = 0x75

    # Scale factors
    ACCEL_SCALE = {2: 16384.0, 4: 8192.0, 8: 4096.0, 16: 2048.0}  # LSB/g
    GYRO_SCALE = {250: 131.0, 500: 65.5, 1000: 32.8, 2000: 16.4}  # LSB/(deg/s)

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self.i2c_address = self.config.get('i2c_address', 0x68)
        self.bus_number = self.config.get('bus_number', 1)
        self.accel_range = self.config.get('accelerometer_range', 2)
        self.gyro_range = self.config.get('gyroscope_range', 250)
        self.filter_bandwidth = self.config.get('filter_bandwidth', 44)

        self._bus = None
        self._offsets = {
            'accel_x': 0.0, 'accel_y': 0.0, 'accel_z': 0.0,
            'gyro_x': 0.0, 'gyro_y': 0.0, 'gyro_z': 0.0,
        }
        self._initialized = False
        self._initialize()

    def _initialize(self) -> None:
        """Initialize the MPU6050 sensor."""
        try:
            import smbus2

            self._bus = smbus2.SMBus(self.bus_number)

            # Check WHO_AM_I register
            whoami = self._bus.read_byte_data(self.i2c_address, self.REG_WHO_AM_I)
            if whoami != 0x68:
                logger.warning(f"MPU6050 WHO_AM_I returned 0x{whoami:02X}, expected 0x68")

            # Wake up sensor
            self._bus.write_byte_data(self.i2c_address, self.REG_PWR_MGMT_1, 0x00)
            time.sleep(0.1)

            # Configure accelerometer range
            accel_config = {2: 0x00, 4: 0x08, 8: 0x10, 16: 0x18}.get(self.accel_range, 0x00)
            self._bus.write_byte_data(self.i2c_address, self.REG_ACCEL_CONFIG, accel_config)

            # Configure gyroscope range
            gyro_config = {250: 0x00, 500: 0x08, 1000: 0x10, 2000: 0x18}.get(self.gyro_range, 0x00)
            self._bus.write_byte_data(self.i2c_address, self.REG_GYRO_CONFIG, gyro_config)

            # Configure DLPF (Digital Low Pass Filter)
            filter_config = {5: 0x06, 10: 0x05, 21: 0x04, 44: 0x03, 94: 0x02, 184: 0x01, 260: 0x00}.get(
                self.filter_bandwidth, 0x03
            )
            self._bus.write_byte_data(self.i2c_address, self.REG_CONFIG, filter_config)

            self._initialized = True
            logger.info(f"MPU6050 hardware initialized at address 0x{self.i2c_address:02X}")

        except ImportError:
            logger.error("smbus2 not available for MPU6050")
        except Exception as e:
            logger.error(f"Failed to initialize MPU6050: {e}")
            self._initialized = False

    def _read_word(self, reg: int) -> int:
        """Read 16-bit signed value from register."""
        high = self._bus.read_byte_data(self.i2c_address, reg)
        low = self._bus.read_byte_data(self.i2c_address, reg + 1)
        value = (high << 8) | low
        return value if value < 32768 else value - 65536

    def read_raw(self) -> Tuple[int, int, int, int, int, int, int]:
        """Read raw sensor values."""
        # Read accelerometer (6 bytes)
        accel_x = self._read_word(self.REG_ACCEL_XOUT_H)
        accel_y = self._read_word(self.REG_ACCEL_XOUT_H + 2)
        accel_z = self._read_word(self.REG_ACCEL_XOUT_H + 4)

        # Read temperature (2 bytes)
        temp_raw = self._read_word(self.REG_TEMP_OUT_H)

        # Read gyroscope (6 bytes)
        gyro_x = self._read_word(self.REG_GYRO_XOUT_H)
        gyro_y = self._read_word(self.REG_GYRO_XOUT_H + 2)
        gyro_z = self._read_word(self.REG_GYRO_XOUT_H + 4)

        return accel_x, accel_y, accel_z, temp_raw, gyro_x, gyro_y, gyro_z

    def read(self) -> MPU6050Reading:
        if not self._initialized:
            raise RuntimeError("MPU6050 not initialized")

        accel_x_raw, accel_y_raw, accel_z_raw, temp_raw, gyro_x_raw, gyro_y_raw, gyro_z_raw = self.read_raw()

        # Apply offsets
        accel_x_raw -= self._offsets['accel_x']
        accel_y_raw -= self._offsets['accel_y']
        accel_z_raw -= self._offsets['accel_z']
        gyro_x_raw -= self._offsets['gyro_x']
        gyro_y_raw -= self._offsets['gyro_y']
        gyro_z_raw -= self._offsets['gyro_z']

        # Convert to physical units
        accel_scale = self.ACCEL_SCALE[self.accel_range]
        gyro_scale = self.GYRO_SCALE[self.gyro_range]

        accel_x = accel_x_raw / accel_scale
        accel_y = accel_y_raw / accel_scale
        accel_z = accel_z_raw / accel_scale

        gyro_x = gyro_x_raw / gyro_scale
        gyro_y = gyro_y_raw / gyro_scale
        gyro_z = gyro_z_raw / gyro_scale

        # Temperature conversion (from datasheet)
        temperature = (temp_raw / 340.0) + 36.53

        # Calculate vibration magnitude (subtract 1g gravity)
        vibration = math.sqrt(accel_x**2 + accel_y**2 + (accel_z - 1.0)**2)

        return MPU6050Reading(
            accel_x=accel_x,
            accel_y=accel_y,
            accel_z=accel_z,
            gyro_x=gyro_x,
            gyro_y=gyro_y,
            gyro_z=gyro_z,
            temperature_c=temperature,
            vibration_magnitude=vibration,
            timestamp=time.time(),
        )

    def calibrate(self, samples: int = 1000) -> bool:
        """Calibrate sensor by averaging readings at rest."""
        if not self._initialized:
            return False

        logger.info(f"Calibrating MPU6050 with {samples} samples...")

        accel_sum = {'x': 0, 'y': 0, 'z': 0}
        gyro_sum = {'x': 0, 'y': 0, 'z': 0}

        for _ in range(samples):
            accel_x_raw, accel_y_raw, accel_z_raw, _, gyro_x_raw, gyro_y_raw, gyro_z_raw = self.read_raw()

            accel_sum['x'] += accel_x_raw
            accel_sum['y'] += accel_y_raw
            accel_sum['z'] += accel_z_raw
            gyro_sum['x'] += gyro_x_raw
            gyro_sum['y'] += gyro_y_raw
            gyro_sum['z'] += gyro_z_raw

            time.sleep(0.001)

        # Calculate offsets (accel_z should be 1g = scale when at rest)
        accel_scale = self.ACCEL_SCALE[self.accel_range]

        self._offsets['accel_x'] = accel_sum['x'] / samples
        self._offsets['accel_y'] = accel_sum['y'] / samples
        self._offsets['accel_z'] = (accel_sum['z'] / samples) - accel_scale  # Subtract 1g
        self._offsets['gyro_x'] = gyro_sum['x'] / samples
        self._offsets['gyro_y'] = gyro_sum['y'] / samples
        self._offsets['gyro_z'] = gyro_sum['z'] / samples

        logger.info(f"MPU6050 calibration completed. Offsets: {self._offsets}")
        return True

    def is_available(self) -> bool:
        return self._initialized

    def get_offsets(self) -> Dict[str, float]:
        return self._offsets.copy()


def create_mpu6050(config: Optional[Dict] = None, mock: bool = False) -> MPU6050Base:
    """Factory function to create MPU6050 instance."""
    if config is None:
        config = get_config().load_config("sensors.yaml", "environmental").get('sensors', {}).get('mpu6050', {})

    if mock or config.get('simulation_mode', True):
        return MPU6050Mock(config)
    else:
        return MPU6050Hardware(config)