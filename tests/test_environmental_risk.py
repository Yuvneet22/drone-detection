import unittest

from src.environmental.risk.risk_calculator import RiskCalculator


class RiskTests(unittest.TestCase):
    def test_categories(self):
        calculator = RiskCalculator()
        scenarios = [
            ((20, 950, 50, 0, 0), 0, "NORMAL"),
            ((55, 750, 85, 7.5, 0.75), 0.375, "MODERATE"),
            ((65, 650, 92.5, 12.5, 1.5), 0.625, "HIGH"),
            ((81, 499, 100, 25, 5), 0.9625, "CRITICAL"),
            ((20, 950, 50, 25, 0), 0.25, "CRITICAL"),
        ]
        for inputs, score, category in scenarios:
            with self.subTest(inputs=inputs):
                result = calculator.assess(*inputs)
                self.assertAlmostEqual(result.overall_score, score)
                self.assertEqual(result.overall_level.value, category)
        self.assertEqual(result.critical_parameters, ["wind_speed"])

    def test_missing_and_invalid(self):
        calculator = RiskCalculator()
        for readings in ({}, {"wind_speed_ms": -2}, {"humidity_percent": 101},
                         {"pressure_hpa": float("nan")}, {"vibration_g": True}):
            with self.subTest(readings=readings):
                result = calculator.assess(**readings)
                self.assertIsNone(result.overall_score)
                self.assertIsNone(result.overall_level)
                self.assertTrue(result.unavailable_parameters)
        critical = calculator.assess(wind_speed_ms=25, humidity_percent=101)
        self.assertIsNone(critical.overall_score)
        self.assertEqual(critical.overall_level.value, "CRITICAL")
        self.assertEqual(critical.critical_parameters, ["wind_speed"])
