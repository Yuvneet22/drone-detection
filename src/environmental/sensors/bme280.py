"""
BME280 Environmental Sensor Interface
Measures temperature, pressure, and humidity via I2C.
"""
import time
import logging
from typing import Optional, Dict, Any
from dataclasses import dataclass
from abc import ABC, abstractmethod

from src.utils.config import get_config
from src.utils.logging import get_logger


logger = get_logger(__name__)


@dataclass
class BME280Reading:
    """BME280 sensor reading."""
    temperature_c: float
    pressure_hpa: float
    humidity_percent: float
    timestamp: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            'temperature_c': self.temperature_c,
            'pressure_hpa': self.pressure_hpa,
            'humidity_percent': self.humidity_percent,
            'timestamp': self.timestamp,
        }


class BME280Base(ABC):
    """Abstract base class for BME280 interface."""

    @abstractmethod
    def read(self) -> BME280Reading:
        pass

    @abstractmethod
    def calibrate(self) -> bool:
        pass

    @abstractmethod
    def is_available(self) -> bool:
        pass


class BME280Mock(BME280Base):
    """Mock BME280 for testing and development."""

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self._base_temp = self.config.get('base_temperature', 25.0)
        self._base_pressure = self.config.get('base_pressure', 1013.25)
        self._base_humidity = self.config.get('base_humidity', 50.0)
        self._noise_level = self.config.get('noise_level', 0.5)
        self._initialized = True
        logger.info("BME280 Mock initialized")

    def read(self) -> BME280Reading:
        import random
        return BME280Reading(
            temperature_c=self._base_temp + random.uniform(-self._noise_level, self._noise_level),
            pressure_hpa=self._base_pressure + random.uniform(-self._noise_level * 2, self._noise_level * 2),
            humidity_percent=max(0, min(100, self._base_humidity + random.uniform(-self._noise_level * 5, self._noise_level * 5))),
            timestamp=time.time(),
        )

    def calibrate(self) -> bool:
        logger.info("BME280 Mock calibration completed")
        return True

    def is_available(self) -> bool:
        return self._initialized


class BME280Hardware(BME280Base):
    """Real BME280 hardware interface using smbus2 or adafruit-circuitpython-bme280."""

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self.i2c_address = self.config.get('i2c_address', 0x76)
        self.bus_number = self.config.get('bus_number', 1)
        self._sensor = None
        self._calibration_data = None
        self._initialize()

    def _initialize(self) -> None:
        """Initialize the BME280 sensor."""
        try:
            # Try adafruit library first
            import board
            import busio
            import adafruit_bme280

            i2c = busio.I2C(board.SCL, board.SDA)
            self._sensor = adafruit_bme280.Adafruit_BME280_I2C(i2c, address=self.i2c_address)

            # Configure oversampling
            oversampling = self.config.get('oversampling', {})
            self._sensor.overscan_temperature = oversampling.get('temperature', 1)
            self._sensor.overscan_pressure = oversampling.get('pressure', 1)
            self._sensor.overscan_humidity = oversampling.get('humidity', 1)

            # Configure filter
            filter_coeff = self.config.get('filter_coefficient', 16)
            filter_map = {0: 0, 2: 1, 4: 2, 8: 3, 16: 4}
            self._sensor.filter = filter_map.get(filter_coeff, 4)

            # Configure standby time
            standby = self.config.get('standby_time', 1000)
            standby_map = {0.5: 0, 62.5: 1, 125: 2, 250: 3, 500: 4, 1000: 5, 2000: 6, 4000: 7}
            self._sensor.standby_period = standby_map.get(standby, 5)

            logger.info(f"BME280 hardware initialized at address 0x{self.i2c_address:02X}")

        except ImportError:
            logger.warning("Adafruit BME280 library not available, trying smbus2")
            self._init_smbus2()
        except Exception as e:
            logger.error(f"Failed to initialize BME280: {e}")
            self._sensor = None

    def _init_smbus2(self) -> None:
        """Initialize using smbus2 (lower level)."""
        try:
            import smbus2

            self._bus = smbus2.SMBus(self.bus_number)

            # Read calibration data
            self._calibration_data = self._read_calibration()

            # Configure sensor
            self._write_register(0xF2, self.config.get('oversampling', {}).get('humidity', 1))  # ctrl_hum
            self._write_register(0xF4, 0x27)  # ctrl_meas: temp/press oversampling x1, normal mode
            self._write_register(0xF5, 0xA0)  # config: filter 16, standby 1000ms

            logger.info("BME280 initialized via smbus2")

        except ImportError:
            logger.error("Neither adafruit_bme280 nor smbus2 available")
            self._sensor = None
        except Exception as e:
            logger.error(f"Failed to initialize BME280 via smbus2: {e}")
            self._sensor = None

    def _read_calibration(self) -> Dict:
        """Read calibration coefficients from sensor."""
        calib = {}
        # Temperature calibration
        calib['dig_T1'] = self._read_u16(0x88)
        calib['dig_T2'] = self._read_s16(0x8A)
        calib['dig_T3'] = self._read_s16(0x8C)
        # Pressure calibration
        calib['dig_P1'] = self._read_u16(0x8E)
        calib['dig_P2'] = self._read_s16(0x90)
        calib['dig_P3'] = self._read_s16(0x92)
        calib['dig_P4'] = self._read_s16(0x94)
        calib['dig_P5'] = self._read_s16(0x96)
        calib['dig_P6'] = self._read_s16(0x98)
        calib['dig_P7'] = self._read_s16(0x9A)
        calib['dig_P8'] = self._read_s16(0x9C)
        calib['dig_P9'] = self._read_s16(0x9E)
        # Humidity calibration
        calib['dig_H1'] = self._read_u8(0xA1)
        calib['dig_H2'] = self._read_s16(0xE1)
        calib['dig_H3'] = self._read_u8(0xE3)
        calib['dig_H4'] = (self._read_s8(0xE4) << 4) | (self._read_u8(0xE5) & 0x0F)
        calib['dig_H5'] = (self._read_s8(0xE6) << 4) | (self._read_u8(0xE5) >> 4)
        calib['dig_H6'] = self._read_s8(0xE7)
        return calib

    def _read_u8(self, reg: int) -> int:
        return self._bus.read_byte_data(self.i2c_address, reg)

    def _read_s8(self, reg: int) -> int:
        val = self._bus.read_byte_data(self.i2c_address, reg)
        return val if val < 128 else val - 256

    def _read_u16(self, reg: int) -> int:
        return self._bus.read_word_data(self.i2c_address, reg)

    def _read_s16(self, reg: int) -> int:
        val = self._bus.read_word_data(self.i2c_address, reg)
        return val if val < 32768 else val - 65536

    def _write_register(self, reg: int, value: int) -> None:
        self._bus.write_byte_data(self.i2c_address, reg, value)

    def _compensate_temperature(self, adc_T: int) -> float:
        """Compensate raw temperature reading."""
        calib = self._calibration_data
        var1 = (adc_T / 16384.0 - calib['dig_T1'] / 1024.0) * calib['dig_T2']
        var2 = ((adc_T / 131072.0 - calib['dig_T1'] / 8192.0) ** 2) * calib['dig_T3']
        t_fine = var1 + var2
        temperature = t_fine / 5120.0
        return temperature, t_fine

    def _compensate_pressure(self, adc_P: int, t_fine: float) -> float:
        """Compensate raw pressure reading."""
        calib = self._calibration_data
        var1 = t_fine / 2.0 - 64000.0
        var2 = var1 * var1 * calib['dig_P6'] / 32768.0
        var2 += var1 * calib['dig_P5'] * 2.0
        var2 = var2 / 4.0 + calib['dig_P4'] * 65536.0
        var1 = (calib['dig_P3'] * var1 * var1 / 524288.0 + calib['dig_P2'] * var1) / 524288.0
        var1 = (1.0 + var1 / 32768.0) * calib['dig_P1']

        if var1 == 0:
            return 0

        pressure = 1048576.0 - adc_P
        pressure = (pressure - var2 / 4096.0) * 6250.0 / var1
        var1 = calib['dig_P9'] * pressure * pressure / 2147483648.0
        var2 = pressure * calib['dig_P8'] / 32768.0
        pressure += (var1 + var2 + calib['dig_P7']) / 16.0

        return pressure / 100.0  # Convert to hPa

    def _compensate_humidity(self, adc_H: int, t_fine: float) -> float:
        """Compensate raw humidity reading."""
        calib = self._calibration_data
        var1 = t_fine - 76800.0
        var1 = (adc_H - (calib['dig_H4'] * 64.0 + calib['dig_H5'] / 16384.0 * var1)) * \
               calib['dig_H2'] / 65536.0 * (1.0 + calib['dig_H6'] / 67108864.0 * var1 * \
               (1.0 + calib['dig_H3'] / 67108864.0 * var1))
        humidity = var1 * (1.0 - calib['dig_H1'] * var1 / 524288.0)
        return max(0.0, min(100.0, humidity))

    def read(self) -> BME280Reading:
        if self._sensor is not None and hasattr(self._sensor, 'temperature'):
            # Adafruit library
            return BME280Reading(
                temperature_c=self._sensor.temperature,
                pressure_hpa=self._sensor.pressure,
                humidity_percent=self._sensor.humidity,
                timestamp=time.time(),
            )
        elif self._bus is not None:
            # smbus2 direct reading
            # Read raw data
            data = self._bus.read_i2c_block_data(self.i2c_address, 0xF7, 8)

            adc_P = (data[0] << 12) | (data[1] << 4) | (data[2] >> 4)
            adc_T = (data[3] << 12) | (data[4] << 4) | (data[5] >> 4)
            adc_H = (data[6] << 8) | data[7]

            temperature, t_fine = self._compensate_temperature(adc_T)
            pressure = self._compensate_pressure(adc_P, t_fine)
            humidity = self._compensate_humidity(adc_H, t_fine)

            return BME280Reading(
                temperature_c=temperature,
                pressure_hpa=pressure,
                humidity_percent=humidity,
                timestamp=time.time(),
            )
        else:
            raise RuntimeError("BME280 not initialized")

    def calibrate(self) -> bool:
        """Perform sensor calibration."""
        if self._sensor is not None:
            # Adafruit library handles calibration internally
            logger.info("BME280 calibration completed (adafruit)")
            return True
        elif self._calibration_data is not None:
            logger.info("BME280 calibration data loaded")
            return True
        return False

    def is_available(self) -> bool:
        return self._sensor is not None or self._bus is not None


def create_bme280(config: Optional[Dict] = None, mock: bool = False) -> BME280Base:
    """Factory function to create BME280 instance."""
    if config is None:
        config = get_config().load_config("sensors.yaml", "environmental").get('sensors', {}).get('bme280', {})

    if mock or config.get('simulation_mode', True):
        return BME280Mock(config)
    else:
        return BME280Hardware(config)