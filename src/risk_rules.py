"""Deterministic cold-chain compliance and operational risk validation rules.

Thresholds mirror `data/policy/Cold_Chain_Incident_SOP_v2.md` (v2.4) so critical
safety checks are computed deterministically rather than left solely to LLM text.
"""

# Instead of asking an LLM whether a shipment is dangerous based entirely on its interpretation,
# you're writing actual Python rules that calculate whether the shipment violates cold-chain safety thresholds.
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

# Why constants instead of writing numbers directly inside if statements?
# if SOP changes, you can update the threshold constants in one place.
FRESH_PERISHABLE_MIN_TEMP_C = 0.0
FRESH_PERISHABLE_MAX_TEMP_C = 4.0
PORT_CONGESTION_CRITICAL_THRESHOLD = 7.0
TIER2_DELAY_PROBABILITY_THRESHOLD = 0.65

SeverityLevel = Literal["LOW", "MODERATE", "HIGH", "CRITICAL"]
# You convert the retrieved data into a TelemetrySnapshot object. Why?
# Because you don't want your risk engine receiving arbitrary dictionaries
# with missing or incorrectly typed values.
class TelemetrySnapshot(BaseModel):
    """Typed telemetry observation for deterministic SOP compliance checking."""
     
    # field() allows you to define additional constraints and 
    # metadata for attributes inside a Pydantic model.
    synthetic_shipment_id: str | None = None
    synthetic_vehicle_id: str | None = None
    latitude: float | None = Field(default=None, ge=-90.0, le=90.0)
    longitude: float | None = Field(default=None, ge=-180.0, le=180.0)
    current_temperature_c: float
    port_congestion_level: float = Field(default=0.0, ge=0.0)
    delay_probability: float = Field(default=0.0, ge=0.0, le=1.0)
    risk_classification: str = Field(default="Low Risk")
    eta_delay_hours: float | None = Field(default=None, ge=0.0)
# Telemetry = the live or recorded data that 
# tells us the current condition of a vehicle, shipment, or its environment.

class RuleViolation(BaseModel):
    """Single deterministic SOP rule breach or advisory trigger."""

    rule_code: str
    severity: SeverityLevel
    summary: str
    recommended_action: str
    requires_human_approval: bool = False
    sop_citation: str


class DeterministicRiskAssessment(BaseModel):
    """Aggregated deterministic evaluation of a shipment telemetry snapshot."""

    overall_severity: SeverityLevel
    compliant: bool
    requires_human_approval: bool
    violations: list[RuleViolation]
    recommended_actions: list[str]

# actual decision engine
# It accepts a validated telemetry snapshot and returns a structured risk assessment.
# It does not call an LLM. It does not make API requests. 
# It simply evaluates Python conditions.
def evaluate_telemetry_compliance(snapshot: TelemetrySnapshot) -> DeterministicRiskAssessment:
    """Evaluate a telemetry snapshot deterministically against Cold-Chain SOP v2.4 rules."""
    violations: list[RuleViolation] = []
    temp = snapshot.current_temperature_c

    # Rule 1: Fresh Perishable temperature bounds (0.0°C – 4.0°C)
    if temp > FRESH_PERISHABLE_MAX_TEMP_C:
        actions = ["Contact driver to restart auxiliary cooling unit immediately."]
        requires_divert = snapshot.eta_delay_hours is not None and snapshot.eta_delay_hours > 1.0
        if requires_divert:
            actions.append(
                "ETA delay exceeds 1 hour: divert vehicle to nearest emergency cold-storage facility."
            )
        else:
            actions.append(
                "Verify ETA delay; if delay exceeds 1 hour, divert to nearest emergency cold-storage facility."
            )

        violations.append(
            RuleViolation(
                rule_code="CRITICAL_TEMP_BREACH",
                severity="CRITICAL",
                summary=(
                    f"IoT temperature {temp:.2f}°C exceeds the {FRESH_PERISHABLE_MAX_TEMP_C:.1f}°C "
                    "fresh perishables ceiling."
                ),
                recommended_action=" ".join(actions),
                requires_human_approval=True,
                sop_citation="Cold_Chain_Incident_SOP_v2.md §1 (Fresh Perishables 0.0°C–4.0°C / Critical Breach > 4.0°C)",
            )
        )
    elif temp < FRESH_PERISHABLE_MIN_TEMP_C:
        violations.append(
            RuleViolation(
                rule_code="SUBZERO_FREEZE_EXCURSION",
                severity="HIGH",
                summary=(
                    f"IoT temperature {temp:.2f}°C is below the {FRESH_PERISHABLE_MIN_TEMP_C:.1f}°C "
                    "minimum threshold for fresh perishables (freeze-damage risk unless cargo is frozen)."
                ),
                recommended_action="Verify cargo classification (fresh vs frozen) and inspect refrigeration setpoint.",
                requires_human_approval=True,
                sop_citation="Cold_Chain_Incident_SOP_v2.md §1 (Fresh Perishables 0.0°C–4.0°C)",
            )
        )

    # Rule 2: Port congestion suspension threshold (> 7.0)
    if snapshot.port_congestion_level > PORT_CONGESTION_CRITICAL_THRESHOLD:
        violations.append(
            RuleViolation(
                rule_code="PORT_CONGESTION_DIVERSION",
                severity="HIGH",
                summary=(
                    f"Port congestion index {snapshot.port_congestion_level:.2f} exceeds "
                    f"{PORT_CONGESTION_CRITICAL_THRESHOLD:.1f}; standard port routing suspended."
                ),
                recommended_action=(
                    "Do not hold freight at the port; divert active shipment to Inland Empire "
                    "Overflow Depot (San Bernardino) for cross-docking."
                ),
                requires_human_approval=True,
                sop_citation="Cold_Chain_Incident_SOP_v2.md §2 (Route Congestion & Diversion Tactics)",
            )
        )

    # Rule 3: Tier 2 Escalation trigger (High Risk + Delay Probability > 0.65)
    is_high_risk = snapshot.risk_classification.strip().lower() == "high risk"
    if is_high_risk and snapshot.delay_probability > TIER2_DELAY_PROBABILITY_THRESHOLD:
        violations.append(
            RuleViolation(
                rule_code="TIER_2_ESCALATION",
                severity="HIGH",
                summary=(
                    f"Shipment classified as 'High Risk' with delay probability {snapshot.delay_probability:.2f} "
                    f"(> {TIER2_DELAY_PROBABILITY_THRESHOLD:.2f})."
                ),
                recommended_action="Escalate incident immediately to Tier 2 Logistics Manager.",
                requires_human_approval=True,
                sop_citation="Cold_Chain_Incident_SOP_v2.md §3 (Risk Classification Triggers)",
            )
        )

    if not violations:
        overall: SeverityLevel = "MODERATE" if is_high_risk else "LOW"
        return DeterministicRiskAssessment(
            overall_severity=overall,
            compliant=True,
            requires_human_approval=False,
            violations=[],
            recommended_actions=["Continue standard telemetry monitoring."],
        )

    severities = {v.severity for v in violations}
    if "CRITICAL" in severities:
        overall = "CRITICAL"
    elif "HIGH" in severities:
        overall = "HIGH"
    elif "MODERATE" in severities:
        overall = "MODERATE"
    else:
        overall = "LOW"

    return DeterministicRiskAssessment(
        overall_severity=overall,
        compliant=False,
        requires_human_approval=any(v.requires_human_approval for v in violations),
        violations=violations,
        recommended_actions=[v.recommended_action for v in violations],
    )


def explain_shipment_risk(
    snapshot: TelemetrySnapshot,
    trend: dict[str, Any] | None = None,
    external_temp_c: float | None = None,
) -> dict[str, Any]:
    """Compute an explainable 0-100 composite risk score with itemized contributing factors."""
    compliance = evaluate_telemetry_compliance(snapshot)
    score = 0
    factors: list[dict[str, Any]] = []

    temp = snapshot.current_temperature_c
    if temp > FRESH_PERISHABLE_MAX_TEMP_C:
        pts = min(45, 30 + int((temp - FRESH_PERISHABLE_MAX_TEMP_C) * 2.5))
        score += pts
        factors.append({"factor": "Critical Temperature Breach", "points": pts, "detail": f"{temp:.2f}°C > 4.0°C ceiling"})
    elif temp < FRESH_PERISHABLE_MIN_TEMP_C:
        pts = 25
        score += pts
        factors.append({"factor": "Sub-Zero Freeze Risk", "points": pts, "detail": f"{temp:.2f}°C < 0.0°C floor"})
    elif temp >= 2.5:
        pts = 15
        score += pts
        factors.append({"factor": "Warm Warning Band", "points": pts, "detail": f"{temp:.2f}°C approaching 4.0°C limit"})

    if trend and trend.get("approaching_breach"):
        pts = 15
        score += pts
        factors.append(
            {
                "factor": "Rising Temperature Trend",
                "points": pts,
                "detail": f"delta={trend.get('temp_delta_c')}°C over {trend.get('point_count')} points",
            }
        )

    if snapshot.port_congestion_level > PORT_CONGESTION_CRITICAL_THRESHOLD:
        pts = 25
        score += pts
        factors.append(
            {
                "factor": "Severe Port Congestion",
                "points": pts,
                "detail": f"PRT_CNG_LVL={snapshot.port_congestion_level:.2f} > 7.0",
            }
        )
    elif snapshot.port_congestion_level >= 5.0:
        pts = 10
        score += pts
        factors.append(
            {
                "factor": "Moderate Port Congestion",
                "points": pts,
                "detail": f"PRT_CNG_LVL={snapshot.port_congestion_level:.2f}",
            }
        )

    is_high_risk = snapshot.risk_classification.strip().lower() == "high risk"
    if is_high_risk and snapshot.delay_probability > TIER2_DELAY_PROBABILITY_THRESHOLD:
        pts = 20
        score += pts
        factors.append(
            {
                "factor": "Tier 2 Escalation Trigger",
                "points": pts,
                "detail": f"High Risk + delay_prob={snapshot.delay_probability:.2f} > 0.65",
            }
        )
    elif snapshot.delay_probability >= 0.5:
        pts = 10
        score += pts
        factors.append(
            {
                "factor": "Elevated Delay Probability",
                "points": pts,
                "detail": f"delay_prob={snapshot.delay_probability:.2f}",
            }
        )

    if external_temp_c is not None and external_temp_c >= 28.0:
        pts = 10
        score += pts
        factors.append(
            {
                "factor": "High Ambient Thermal Load",
                "points": pts,
                "detail": f"External weather {external_temp_c:.1f}°C increases cooling load",
            }
        )

    bounded_score = min(100, score)
    if bounded_score >= 70 or compliance.overall_severity == "CRITICAL":
        health_status = "CRITICAL"
    elif bounded_score >= 45 or compliance.overall_severity == "HIGH":
        health_status = "WARNING"
    elif bounded_score >= 20 or compliance.overall_severity == "MODERATE":
        health_status = "ELEVATED"
    else:
        health_status = "HEALTHY"

    explanation = (
        "; ".join(f"{f['factor']} (+{f['points']}): {f['detail']}" for f in factors)
        if factors
        else "All monitored telemetry thresholds are within normal operating limits."
    )

    return {
        "risk_score": bounded_score,
        "health_status": health_status,
        "compliant": compliance.compliant,
        "overall_severity": compliance.overall_severity,
        "requires_human_approval": compliance.requires_human_approval,
        "factors": factors,
        "explanation": explanation,
        "violations": [v.model_dump() for v in compliance.violations],
    }

# For example, suppose the user asks:
# Is shipment SYN-SHP-123 safe?

# The workflow might do this:
    # 1. SQL tool retrieves shipment telemetry.
    # 2. TelemetrySnapshot validates the data.
    # 3. evaluate_telemetry_compliance() evaluates the SOP rules.
    # 4. It returns a structured risk assessment.
    # 5. The LLM uses that assessment to formulate its answer.
    # For identical inputs, your Python risk engine produces identical outputs.