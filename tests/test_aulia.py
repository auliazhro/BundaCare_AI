from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent_1_screening import screening_agent_node  # noqa: E402


def valid_patient_data() -> Dict[str, Any]:
    """Return a representative valid input record."""
    return {
        "Age": 25,
        "SystolicBP": 120,
        "DiastolicBP": 80,
        "BS": 7.0,
        "BodyTemp": 98.6,
        "HeartRate": 80,
    }


class ScreeningAgentNodeTests(unittest.TestCase):
    """Test screening and validation behavior."""

    def test_01_valid_patient_data(self):
        result = screening_agent_node({"raw_data": valid_patient_data()})
        self.assertTrue(result["is_valid"])
        self.assertIsNotNone(result["cleaned_data"])
        self.assertEqual(len(result["cleaned_data"]), 6)
        self.assertTrue(all(isinstance(v, float) for v in result["cleaned_data"].values()))

    def test_02_invalid_heart_rate_zero(self):
        data = valid_patient_data()
        data["HeartRate"] = 0
        result = screening_agent_node({"raw_data": data})
        self.assertFalse(result["is_valid"])
        self.assertIsNone(result["cleaned_data"])
        self.assertTrue(any("HeartRate" in note for note in result["validation_notes"]))

    def test_03_diastolic_greater_than_systolic(self):
        data = valid_patient_data()
        data["SystolicBP"] = 80
        data["DiastolicBP"] = 90
        result = screening_agent_node({"raw_data": data})
        self.assertFalse(result["is_valid"])
        self.assertTrue(any("Relasi tekanan darah" in note for note in result["validation_notes"]))

    def test_04_missing_required_feature(self):
        data = valid_patient_data()
        del data["BodyTemp"]
        result = screening_agent_node({"raw_data": data})
        self.assertFalse(result["is_valid"])
        self.assertIsNone(result["cleaned_data"])
        self.assertTrue(any("BodyTemp" in note for note in result["validation_notes"]))

    def test_05_non_numeric_value(self):
        data = valid_patient_data()
        data["Age"] = "dua puluh lima"
        result = screening_agent_node({"raw_data": data})
        self.assertFalse(result["is_valid"])
        self.assertTrue(any("Age" in note and "dikonversi" in note for note in result["validation_notes"]))

    def test_06_value_outside_operational_limit(self):
        data = valid_patient_data()
        data["Age"] = 100
        result = screening_agent_node({"raw_data": data})
        self.assertFalse(result["is_valid"])
        self.assertTrue(any("Age" in note and "di luar" in note for note in result["validation_notes"]))

    def test_07_empty_string_is_rejected(self):
        data = valid_patient_data()
        data["BS"] = "   "
        result = screening_agent_node({"raw_data": data})
        self.assertFalse(result["is_valid"])
        self.assertTrue(any("BS" in note and "kosong" in note for note in result["validation_notes"]))

    def test_08_raw_data_is_not_modified(self):
        data = valid_patient_data()
        original = data.copy()
        screening_agent_node({"raw_data": data})
        self.assertEqual(data, original)


if __name__ == "__main__":
    print("=" * 62)
    print("       BUNDACARE AI - AGENT 1 VALIDATION TEST")
    print("=" * 62)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ScreeningAgentNodeTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    print("-" * 62)
    print(f"Total Tests : {result.testsRun}")
    print(f"Passed      : {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"Failed      : {len(result.failures) + len(result.errors)}")
    print("Result      : " + ("ALL TESTS PASSED" if result.wasSuccessful() else "SOME TESTS FAILED"))
    print("=" * 62)
    sys.exit(0 if result.wasSuccessful() else 1)
