"""
Environmental Risk Assessment Engine
Calculates risk scores and levels based on sensor readings.
"""
import logging
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum

from src.utils.config import get_config
from src.utils.logging import get_logger


logger = get_logger(__name__)


class RiskLevel(Enum):
    """Environmental risk levels."""
    NORMAL = "NORMAL"
    MODERATE = "MODERATE"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


@dataclass
class RiskThresholds:
    """Risk thresholds for a single parameter."""
    parameter: str
    unit: str
    normal_max: float
    moderate_max: float
    high_max: float
    critical_max: float
    normal_min: Optional[float] = None
    moderate_min: Optional[float] = None
    high_min: Optional[float] = None
    critical_min: Optional[float] = None


@dataclass
class RiskScore:
    """Individual parameter risk score."""
    parameter: str
    value: float
    score: float  # 0.0 to 1.0
    level: RiskLevel
    threshold: RiskThresholds


@dataclass
class RiskAssessment:
    """Complete risk assessment result."""
    overall_score: float  # 0.0 to 1.0
    overall_level: RiskLevel
    parameter_scores: List[RiskScore]
    weights: Dict[str, float]
    timestamp: float
    recommendations: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            'overall_score': self.overall_score,
            'overall_level': self.overall_level.value,
            'parameter_scores': [
                {
                    'parameter': s.parameter,
                    'value': s.value,
                    'score': s.score,
                    'level': s.level.value,
                }
                for s in self.parameter_scores
            ],
            'weights': self.weights,
            'timestamp': self.timestamp,
            'recommendations': self.recommendations,
        }


class RiskCalculator:
    """Calculates environmental risk based on sensor readings."""

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or get_config().load_config("sensors.yaml", "environmental")

        # Load thresholds
        self.thresholds = self._load_thresholds()

        # Load weights
        self.weights = self.config.get('risk_weights', {
            'temperature': 0.20,
            'pressure': 0.15,
            'humidity': 0.15,
            'wind_speed': 0.25,
            'vibration': 0.25,
        })

        # Load risk levels
        self.risk_levels = self.config.get('risk_levels', [
            {'name': 'NORMAL', 'score_max': 0.25},
            {'name': 'MODERATE', 'score_max': 0.50},
            {'name': 'HIGH', 'score_max': 0.75},
            {'name': 'CRITICAL', 'score_max': 1.00},
        ])

        # Load recommendations
        self.recommendations = self.config.get('safety_recommendations', {})

        # Normalize weights
        total_weight = sum(self.weights.values())
        if total_weight > 0:
            self.weights = {k: v / total_weight for k, v in self.weights.items()}

    def _load_thresholds(self) -> Dict[str, RiskThresholds]:
        """Load risk thresholds from config."""
        thresholds_config = self.config.get('risk_thresholds', {})
        thresholds = {}

        for param, config in thresholds_config.items():
            thresholds[param] = RiskThresholds(
                parameter=param,
                unit=config.get('unit', ''),
                normal_min=config.get('normal_min'),
                normal_max=config.get('normal_max'),
                moderate_min=config.get('moderate_min'),
                moderate_max=config.get('moderate_max'),
                high_min=config.get('high_min'),
                high_max=config.get('high_max'),
                critical_min=config.get('critical_min'),
                critical_max=config.get('critical_max'),
            )

        return thresholds

    def calculate_parameter_score(
        self,
        value: float,
        threshold: RiskThresholds
    ) -> Tuple[float, RiskLevel]:
        """Calculate risk score for a single parameter (0.0 to 1.0)."""
        # For parameters with only upper bounds (wind_speed, vibration)
        if threshold.normal_min is None:
            return self._calculate_upper_bound_score(value, threshold)
        else:
            return self._calculate_bounded_score(value, threshold)

    def _calculate_upper_bound_score(self, value: float, threshold: RiskThresholds) -> Tuple[float, RiskLevel]:
        """Calculate score for upper-bound only parameters."""
        if value <= threshold.normal_max:
            # Normal range: 0.0 to 0.25
            score = (value / threshold.normal_max) * 0.25 if threshold.normal_max > 0 else 0.0
            return min(score, 0.25), RiskLevel.NORMAL

        elif value <= threshold.moderate_max:
            # Moderate range: 0.25 to 0.50
            range_size = threshold.moderate_max - threshold.normal_max
            if range_size > 0:
                score = 0.25 + ((value - threshold.normal_max) / range_size) * 0.25
            else:
                score = 0.375
            return min(score, 0.50), RiskLevel.MODERATE

        elif value <= threshold.high_max:
            # High range: 0.50 to 0.75
            range_size = threshold.high_max - threshold.moderate_max
            if range_size > 0:
                score = 0.50 + ((value - threshold.moderate_max) / range_size) * 0.25
            else:
                score = 0.625
            return min(score, 0.75), RiskLevel.HIGH

        else:
            # Critical range: 0.75 to 1.0
            range_size = threshold.critical_max - threshold.high_max
            if range_size > 0:
                score = 0.75 + min(1.0, (value - threshold.high_max) / range_size) * 0.25
            else:
                score = 0.875
            return min(score, 1.0), RiskLevel.CRITICAL

    def _calculate_bounded_score(self, value: float, threshold: RiskThresholds) -> Tuple[float, RiskLevel]:
        """Calculate score for parameters with both upper and lower bounds."""
        # Check if within normal range
        if (threshold.normal_min is not None and value >= threshold.normal_min and
            threshold.normal_max is not None and value <= threshold.normal_max):
            # Normal: score based on distance from center
            center = (threshold.normal_min + threshold.normal_max) / 2
            max_dev = max(center - threshold.normal_min, threshold.normal_max - center)
            deviation = abs(value - center)
            score = (deviation / max_dev) * 0.25 if max_dev > 0 else 0.0
            return min(score, 0.25), RiskLevel.NORMAL

        # Check moderate range (below normal)
        if (threshold.moderate_min is not None and value >= threshold.moderate_min and
            threshold.normal_min is not None and value < threshold.normal_min):
            range_size = threshold.normal_min - threshold.moderate_min
            if range_size > 0:
                score = 0.25 + ((threshold.normal_min - value) / range_size) * 0.25
            else:
                score = 0.375
            return min(score, 0.50), RiskLevel.MODERATE

        # Check moderate range (above normal)
        if (threshold.normal_max is not None and value > threshold.normal_max and
            threshold.moderate_max is not None and value <= threshold.moderate_max):
            range_size = threshold.moderate_max - threshold.normal_max
            if range_size > 0:
                score = 0.25 + ((value - threshold.normal_max) / range_size) * 0.25
            else:
                score = 0.375
            return min(score, 0.50), RiskLevel.MODERATE

        # Check high range (below moderate)
        if (threshold.high_min is not None and value >= threshold.high_min and
            threshold.moderate_min is not None and value < threshold.moderate_min):
            range_size = threshold.moderate_min - threshold.high_min
            if range_size > 0:
                score = 0.50 + ((threshold.moderate_min - value) / range_size) * 0.25
            else:
                score = 0.625
            return min(score, 0.75), RiskLevel.HIGH

        # Check high range (above moderate)
        if (threshold.moderate_max is not None and value > threshold.moderate_max and
            threshold.high_max is not None and value <= threshold.high_max):
            range_size = threshold.high_max - threshold.moderate_max
            if range_size > 0:
                score = 0.50 + ((value - threshold.moderate_max) / range_size) * 0.25
            else:
                score = 0.625
            return min(score, 0.75), RiskLevel.HIGH

        # Critical range
        if (threshold.critical_min is not None and value < threshold.critical_min) or \
           (threshold.critical_max is not None and value > threshold.critical_max):
            return 1.0, RiskLevel.CRITICAL

        # Default to high if in gap
        return 0.75, RiskLevel.HIGH

    def assess(
        self,
        temperature_c: Optional[float] = None,
        pressure_hpa: Optional[float] = None,
        humidity_percent: Optional[float] = None,
        wind_speed_ms: Optional[float] = None,
        vibration_g: Optional[float] = None,
    ) -> RiskAssessment:
        """Perform complete risk assessment."""
        import time

        parameter_scores = []

        # Temperature
        if temperature_c is not None and 'temperature' in self.thresholds:
            score, level = self.calculate_parameter_score(temperature_c, self.thresholds['temperature'])
            parameter_scores.append(RiskScore(
                parameter='temperature',
                value=temperature_c,
                score=score,
                level=level,
                threshold=self.thresholds['temperature'],
            ))

        # Pressure
        if pressure_hpa is not None and 'pressure' in self.thresholds:
            score, level = self.calculate_parameter_score(pressure_hpa, self.thresholds['pressure'])
            parameter_scores.append(RiskScore(
                parameter='pressure',
                value=pressure_hpa,
                score=score,
                level=level,
                threshold=self.thresholds['pressure'],
            ))

        # Humidity
        if humidity_percent is not None and 'humidity' in self.thresholds:
            score, level = self.calculate_parameter_score(humidity_percent, self.thresholds['humidity'])
            parameter_scores.append(RiskScore(
                parameter='humidity',
                value=humidity_percent,
                score=score,
                level=level,
                threshold=self.thresholds['humidity'],
            ))

        # Wind speed
        if wind_speed_ms is not None and 'wind_speed' in self.thresholds:
            score, level = self.calculate_parameter_score(wind_speed_ms, self.thresholds['wind_speed'])
            parameter_scores.append(RiskScore(
                parameter='wind_speed',
                value=wind_speed_ms,
                score=score,
                level=level,
                threshold=self.thresholds['wind_speed'],
            ))

        # Vibration
        if vibration_g is not None and 'vibration' in self.thresholds:
            score, level = self.calculate_parameter_score(vibration_g, self.thresholds['vibration'])
            parameter_scores.append(RiskScore(
                parameter='vibration',
                value=vibration_g,
                score=score,
                level=level,
                threshold=self.thresholds['vibration'],
            ))

        # Calculate weighted overall score
        overall_score = 0.0
        total_weight = 0.0

        for ps in parameter_scores:
            weight = self.weights.get(ps.parameter, 0.0)
            overall_score += ps.score * weight
            total_weight += weight

        if total_weight > 0:
            overall_score /= total_weight

        # Determine overall level
        overall_level = RiskLevel.NORMAL
        for level_config in self.risk_levels:
            if overall_score <= level_config['score_max']:
                overall_level = RiskLevel(level_config['name'])
                break

        # Get recommendations
        recommendations = self.recommendations.get(overall_level.value, [])

        return RiskAssessment(
            overall_score=overall_score,
            overall_level=overall_level,
            parameter_scores=parameter_scores,
            weights=self.weights.copy(),
            timestamp=time.time(),
            recommendations=recommendations,
        )

    def assess_from_data(self, data: Dict[str, Any]) -> RiskAssessment:
        """Perform risk assessment from environmental data dict."""
        return self.assess(
            temperature_c=data.get('temperature_c'),
            pressure_hpa=data.get('pressure_hpa'),
            humidity_percent=data.get('humidity_percent'),
            wind_speed_ms=data.get('wind_speed_ms'),
            vibration_g=data.get('vibration_g'),
        )


def create_risk_calculator(config: Optional[Dict] = None) -> RiskCalculator:
    """Factory function to create RiskCalculator."""
    return RiskCalculator(config)