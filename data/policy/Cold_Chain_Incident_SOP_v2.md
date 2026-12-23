# Southern California Logistics Operations
## Standard Operating Procedure (SOP): Cold-Chain & Transit Anomalies
**Version:** 2.4 | **Effective Date:** Jan 2021 | **Confidentiality:** Internal Operations Only

### 1. Temperature Control & Spoilage Prevention (Cold-Chain)
All refrigerated fleets must maintain strict IoT temperature compliance to prevent cargo spoilage.
* **Fresh Perishables:** IoT temperature must remain between **0.0°C and 4.0°C**.
* **Preventive Warning Band (Approaching Violation):** If IoT temperature enters **2.5°C to 4.0°C** with a rising trend across consecutive readings, the dispatcher must trigger a preventive cooling-unit diagnostic with the driver before a breach occurs.
* **Critical Breach:** If `IOT_TEMP_VAL_C` exceeds **4.0°C**, an immediate cold-chain breach is declared.
* **Sub-Zero Excursion:** If `IOT_TEMP_VAL_C` drops below **0.0°C** on fresh perishable cargo, verify whether the load is frozen-designated or experiencing a freeze excursion, and inspect the refrigeration setpoint.
* **Mitigation Protocol:** The dispatcher must immediately contact the driver to restart the auxiliary cooling unit. If ETA delay is greater than 1 hour, divert the vehicle to the nearest emergency cold-storage facility.

### 2. Route Congestion & Diversion Tactics
Port congestion heavily impacts SLA compliance.
* **Port of Long Beach / LA:** If port congestion level (`PRT_CNG_LVL`) exceeds a severity index of **7.0**, standard routing is suspended.
* **Mitigation Protocol:** Do not hold freight at the port. Divert all active shipments to the **Inland Empire Overflow Depot (San Bernardino)** for cross-docking.

### 3. Risk Classification & Escalation Matrix (Tier 1 vs. Tier 2)
* **Tier 1 Escalation (Shift Dispatcher / Control Tower Lead):** First-line operational response for single-factor preventive warnings (temperature rising in `2.5°C–4.0°C`), `Moderate Risk` alerts, or `High Risk` shipments where `DELAY_PROB_DEC` is **0.65 or lower**. Tier 1 dispatchers verify telemetry trends, contact drivers for cooling-unit diagnostics, and monitor corridor weather.
* **Tier 2 Escalation (Tier 2 Logistics Manager):** Any shipment classified as **"High Risk"** (`RISK_CLS_TXT` = High Risk) combined with a delay probability (`DELAY_PROB_DEC`) greater than **0.65** must be escalated immediately to the **Tier 2 Logistics Manager**. Critical breaches (`> 4.0°C` with ETA delay `> 1 hour`) and mandatory port diversions (`PRT_CNG_LVL > 7.0`) also require Tier 2 oversight.

### 4. Consequential Action Authorization & Auditability
* All consequential interventions (auxiliary cooling restart dispatch, emergency cold-storage diversion, San Bernardino cross-dock diversion, and Tier 2 manager escalation) require explicit **human dispatcher approval** before execution.
* Every alert, approval/rejection decision, and execution outcome must be logged with timestamps, SOP citations, and shipment/vehicle identifiers for compliance auditing.
