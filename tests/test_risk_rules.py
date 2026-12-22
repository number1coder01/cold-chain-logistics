"""Offline unit tests for deterministic cold-chain SOP compliance rules."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.risk_rules import TelemetrySnapshot, evaluate_telemetry_compliance


class TestDeterministicRiskRules(unittest.TestCase):
    """Tests SOP v2.4 threshold checks in `src.risk_rules`."""

    def test_compliant_fresh_perishable_shipment(self) -> None:
        snap = TelemetrySnapshot(
            synthetic_shipment_id="SYN-SHP-001",
            current_temperature_c=2.4,
            port_congestion_level=3.1,
            delay_probability=0.25,
            risk_classification="Low Risk",
        )
        res = evaluate_telemetry_compliance(snap)
        self.assertTrue(res.compliant)
        self.assertFalse(res.requires_human_approval)
        self.assertEqual(res.overall_severity, "LOW")
        self.assertEqual(res.violations, [])

    def test_critical_temperature_breach_with_eta_delay_diversion(self) -> None:
        snap = TelemetrySnapshot(
            synthetic_shipment_id="SYN-SHP-002",
            current_temperature_c=6.8,
            port_congestion_level=2.0,
            delay_probability=0.40,
            risk_classification="Moderate Risk",
            eta_delay_hours=1.5,
        )
        res = evaluate_telemetry_compliance(snap)
        self.assertFalse(res.compliant)
        self.assertTrue(res.requires_human_approval)
        self.assertEqual(res.overall_severity, "CRITICAL")
        codes = [v.rule_code for v in res.violations]
        self.assertEqual(codes, ["CRITICAL_TEMP_BREACH"])
        self.assertIn("divert vehicle", res.violations[0].recommended_action.lower())

    def test_subzero_freeze_excursion(self) -> None:
        snap = TelemetrySnapshot(
            current_temperature_c=-3.5,
            port_congestion_level=2.0,
            delay_probability=0.1,
            risk_classification="Low Risk",
        )
        res = evaluate_telemetry_compliance(snap)
        self.assertFalse(res.compliant)
        self.assertEqual(res.overall_severity, "HIGH")
        self.assertEqual(res.violations[0].rule_code, "SUBZERO_FREEZE_EXCURSION")

    def test_combined_domino_port_congestion_and_tier2_escalation(self) -> None:
        snap = TelemetrySnapshot(
            synthetic_shipment_id="SYN-SHP-LA-99",
            current_temperature_c=10.6,
            port_congestion_level=8.2,
            delay_probability=0.92,
            risk_classification="High Risk",
            eta_delay_hours=2.0,
        )
        res = evaluate_telemetry_compliance(snap)
        self.assertFalse(res.compliant)
        self.assertTrue(res.requires_human_approval)
        self.assertEqual(res.overall_severity, "CRITICAL")
        codes = {v.rule_code for v in res.violations}
        self.assertEqual(
            codes,
            {"CRITICAL_TEMP_BREACH", "PORT_CONGESTION_DIVERSION", "TIER_2_ESCALATION"},
        )


if __name__ == "__main__":
    unittest.main()
