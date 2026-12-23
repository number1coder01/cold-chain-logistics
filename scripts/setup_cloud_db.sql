-- ====================================================================
-- FDE CLOUD SQL SERVER SCHEMA & LEAST-PRIVILEGE SETUP (IDEMPOTENT)
-- Target: Shared/managed SQL Server databases (e.g., MonsterASP.NET Free DB)
--         where server-wide CREATE LOGIN / master access is unavailable.
--
-- Prerequisites on shared hosting:
--   1. Run scripts/ingest_legacy_data.py against your target database first.
--   2. Create your restricted secondary DB user (e.g. $(SQL_AGENT_USER)) in
--      your hosting control panel with minimal rights, OR run as main DB owner.
-- ====================================================================

IF NOT EXISTS (SELECT 1 FROM sys.schemas WHERE name = N'FDE_VIEWS')
BEGIN
    EXEC(N'CREATE SCHEMA FDE_VIEWS');
END
GO

IF OBJECT_ID(N'dbo.TBL_SC_FLEET_HIST_RAW', N'U') IS NOT NULL
AND NOT EXISTS (
    SELECT 1
    FROM sys.indexes
    WHERE name = N'IX_TBL_SC_FLEET_HIST_RAW_COORDS'
      AND object_id = OBJECT_ID(N'dbo.TBL_SC_FLEET_HIST_RAW')
)
BEGIN
    CREATE NONCLUSTERED INDEX IX_TBL_SC_FLEET_HIST_RAW_COORDS
    ON dbo.TBL_SC_FLEET_HIST_RAW (V_LAT, V_LON)
    INCLUDE (IOT_TEMP_VAL_C, DELAY_PROB_DEC, PRT_CNG_LVL);
END
GO

-- NOTE: dbo.TBL_SC_FLEET_HIST_RAW contains no native shipment_id or vehicle_id columns.
--       [Synthetic_Shipment_ID] (SYN-SHP-*) and [Synthetic_Vehicle_ID] (SYN-VEH-*)
--       are deterministic synthetic identifiers hashed from telemetry attributes.
CREATE OR ALTER VIEW FDE_VIEWS.VW_ACTIVE_FLEET AS
SELECT
    CONCAT(
        'SYN-SHP-',
        RIGHT(CONVERT(VARCHAR(64), HASHBYTES('SHA2_256', CONCAT(
            CAST(COALESCE(TS_UTC, '') AS VARCHAR(64)), '|',
            CONVERT(VARCHAR(16), CAST(CAST(COALESCE(V_LAT, 0) AS FLOAT) AS BINARY(8)), 2), '|',
            CONVERT(VARCHAR(16), CAST(CAST(COALESCE(V_LON, 0) AS FLOAT) AS BINARY(8)), 2), '|',
            CONVERT(VARCHAR(16), CAST(CAST(COALESCE(IOT_TEMP_VAL_C, 0) AS FLOAT) AS BINARY(8)), 2), '|',
            CONVERT(VARCHAR(16), CAST(CAST(COALESCE(CGO_COND_CD, 0) AS FLOAT) AS BINARY(8)), 2)
        )), 2), 12)
    ) AS [Synthetic_Shipment_ID],
    CONCAT(
        'SYN-VEH-',
        RIGHT(CONVERT(VARCHAR(64), HASHBYTES('SHA2_256', CONCAT(
            STR(ROUND(COALESCE(V_LAT, 0), 1), 8, 1), '|',
            STR(ROUND(COALESCE(V_LON, 0), 1), 8, 1)
        )), 2), 8)
    ) AS [Synthetic_Vehicle_ID],
    TS_UTC AS [Timestamp],
    V_LAT AS [Latitude],
    V_LON AS [Longitude],
    CAST(IOT_TEMP_VAL_C AS FLOAT) AS [Current_Temperature_C],
    CGO_COND_CD AS [Cargo_Condition_Code],
    RISK_CLS_TXT AS [Risk_Classification],
    DELAY_PROB_DEC AS [Delay_Probability],
    PRT_CNG_LVL AS [Port_Congestion_Level],
    RT_RSK_IDX AS [Route_Risk_Index]
FROM dbo.TBL_SC_FLEET_HIST_RAW;
GO

IF OBJECT_ID(N'FDE_VIEWS.AgentAuditLog', N'U') IS NULL
BEGIN
    CREATE TABLE FDE_VIEWS.AgentAuditLog (
        LogID INT IDENTITY(1,1) PRIMARY KEY,
        Timestamp DATETIME DEFAULT GETDATE(),
        SessionID VARCHAR(50),
        NodeExecuted VARCHAR(50),
        ToolName VARCHAR(100),
        Content NVARCHAR(MAX)
    );
END
GO

IF OBJECT_ID(N'FDE_VIEWS.OperationalInterventions', N'U') IS NULL
BEGIN
    CREATE TABLE FDE_VIEWS.OperationalInterventions (
        InterventionID INT IDENTITY(1,1) PRIMARY KEY,
        AlertCode VARCHAR(40) NOT NULL UNIQUE,
        CreatedAt DATETIME DEFAULT GETDATE(),
        UpdatedAt DATETIME DEFAULT GETDATE(),
        SessionID VARCHAR(64),
        SyntheticShipmentID VARCHAR(32),
        SyntheticVehicleID VARCHAR(32),
        Severity VARCHAR(16) NOT NULL,
        ActionType VARCHAR(64) NOT NULL,
        ProposedAction NVARCHAR(MAX) NOT NULL,
        Rationale NVARCHAR(MAX),
        SOPCitation NVARCHAR(500),
        Status VARCHAR(32) NOT NULL,
        Reviewer VARCHAR(100),
        ReviewerNotes NVARCHAR(MAX),
        ExecutionOutcome NVARCHAR(MAX),
        IsSimulated BIT NOT NULL DEFAULT 1
    );
END
GO

-- Apply database-level permissions if $(SQL_AGENT_USER) already exists in this database
IF DATABASE_PRINCIPAL_ID(N'$(SQL_AGENT_USER)') IS NOT NULL
BEGIN
    GRANT SELECT ON FDE_VIEWS.VW_ACTIVE_FLEET TO [$(SQL_AGENT_USER)];
    GRANT INSERT ON FDE_VIEWS.AgentAuditLog TO [$(SQL_AGENT_USER)];
    DENY SELECT ON FDE_VIEWS.AgentAuditLog TO [$(SQL_AGENT_USER)];
    GRANT SELECT, INSERT, UPDATE ON FDE_VIEWS.OperationalInterventions TO [$(SQL_AGENT_USER)];
    DENY DELETE ON FDE_VIEWS.OperationalInterventions TO [$(SQL_AGENT_USER)];
    IF OBJECT_ID(N'dbo.TBL_SC_FLEET_HIST_RAW', N'U') IS NOT NULL
    BEGIN
        DENY SELECT ON dbo.TBL_SC_FLEET_HIST_RAW TO [$(SQL_AGENT_USER)];
    END
    DENY INSERT, UPDATE, DELETE, ALTER ON SCHEMA::dbo TO [$(SQL_AGENT_USER)];
END
GO

-- ====================================================================
-- CLOUD VS. LOCAL SQL SERVER SETUP: ARCHITECTURAL NOTES
--
-- This file is the cloud-compatible counterpart of
-- scripts/setup_security_and_view.sql.
--
-- LOCAL SETUP:
--   The local setup assumes control over the SQL Server instance.
--   It can create a server-level SQL LOGIN and then map that login
--   to a database USER. This requires server-level permissions.
--
-- CLOUD / SHARED-HOSTING SETUP:
--   Shared SQL Server providers generally do not grant server-level
--   access (for example, access to master or permission to CREATE LOGIN).
--   Therefore, this script assumes the restricted SQL_AGENT_USER has
--   already been created inside the target database through the hosting
--   control panel or by the database owner.
--
--   DATABASE_PRINCIPAL_ID() checks whether that database user exists.
--   If it exists, the script applies the required database-level grants
--   and denials. It does not create a server login or database user.
--
-- OBJECTS CREATED:
--   1. FDE_VIEWS schema: separates application-facing objects from dbo.
--   2. VW_ACTIVE_FLEET view: exposes renamed telemetry columns and
--      deterministic synthetic shipment/vehicle identifiers.
--   3. AgentAuditLog: stores workflow/tool audit events.
--   4. OperationalInterventions: stores proposed actions, reviewer
--      decisions, and simulated execution outcomes.
--
-- LEAST-PRIVILEGE PERMISSIONS:
--   - SELECT on VW_ACTIVE_FLEET: agent can read approved fleet telemetry.
--   - INSERT on AgentAuditLog: agent can append audit events.
--   - DENY SELECT on AgentAuditLog: agent cannot read audit history;
--     the separate admin connection is intended to read it.
--   - SELECT, INSERT, UPDATE on OperationalInterventions: agent can
--     create alerts, retrieve intervention history, and record decisions.
--   - DENY DELETE on OperationalInterventions: agent cannot delete
--     intervention records.
--   - DENY SELECT on the raw fleet table: agent must use the approved view.
--   - DENY INSERT, UPDATE, DELETE, ALTER on dbo: blocks direct mutation
--     or alteration of objects in the raw-data schema.
--
-- IMPORTANT DEPLOYMENT / VERIFICATION NOTES:
--   1. The permission block is conditional. If SQL_AGENT_USER does not
--      exist, this script currently skips the grants and continues.
--      Verify the user exists before treating initialization as successful;
--      ideally, make a missing-user condition fail explicitly.
--   2. The admin database account must have the permissions required by
--      get_audit_history() to SELECT from FDE_VIEWS.AgentAuditLog.
--   3. A successful SELECT from VW_ACTIVE_FLEET proves read access to that
--      view, not that all restricted access is denied. Test permissions
--      using the actual agent account after provisioning.
--   4. The script creates database objects and applies database-level
--      permissions; it does not provision hosting accounts, server logins,
--      or guarantee that the provider permits every GRANT/DENY operation.
--   5. The application still uses its SQL guardrails as an additional
--      safety layer. Database permissions remain the enforcement boundary
--      for what the agent's database identity can actually access.
--
-- In short:
--   Local setup: server-level login creation + database user/permissions.
--   Cloud setup: pre-created database user + database-level permissions.
--   The application architecture is unchanged; only database provisioning
--   and the available security-administration boundary differ.
-- ====================================================================