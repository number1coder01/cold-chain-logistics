-- ====================================================================
-- FDE ENTERPRISE SECURITY & SEMANTIC LAYER SCRIPT
-- Purpose: Protect the legacy DB from LLM hallucinations and mutations,
--          provide deterministic synthetic entity identifiers, and
--          provision the append-only audit log table. (Idempotent)
--
-- Usage via sqlcmd:
--   sqlcmd -S localhost,1433 -U sa -P "$SQL_ADMIN_PASSWORD" -v SQL_AGENT_PASSWORD="$SQL_AGENT_PASSWORD" -i scripts/setup_security_and_view.sql
-- Or run via:
--   uv run python scripts/init_db.py
-- ====================================================================

-- 1. Create a dedicated schema for our clean AI views [Creates a separate schema for AI-facing objects.]
-- You don't want your AI agent interacting directly with your legacy dbo tables.
-- Instead, you expose selected information through a separate schema.

IF NOT EXISTS (SELECT 1 FROM sys.schemas WHERE name = N'FDE_VIEWS')
BEGIN
    EXEC(N'CREATE SCHEMA FDE_VIEWS');
END
GO -- GO only works inside Microsoft terminal tools.

-- 2. Add geospatial index on legacy raw table for coordinate filtering [2. Adds an index to speed up coordinate-based queries.]
-- An index helps SQL Server locate matching records more efficiently.
-- Index on the (latitude, longitude) columns helps SQL Server quickly find vehicles within a specific geographic area.
-- Also, this is not a true geospatial index. It's a conventional composite B-tree index on latitude and longitude. 
-- Its effectiveness depends on your query patterns.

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

-- 2. Create the Semantic View (Translating legacy junk to clean English) + adding synthetic IDs
-- Creates a semantic view with synthetic shipment and vehicle IDs.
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

-- 4. Provision append-only audit log table if absent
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

-- 4b. Provision durable operational alerts & intervention decisions table if absent
-- Stores pending approvals, human decisions, and simulated/auditable execution outcomes
-- across application restarts (separate from ephemeral LangGraph MemorySaver state).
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

-- 3. Create a strict Read-Only Login and User for the AI Agent
-- Pass $(SQL_AGENT_PASSWORD) via sqlcmd -v or scripts/init_db.py (never commit real passwords).
IF SUSER_ID(N'USR_FDE_RO') IS NULL
BEGIN
    CREATE LOGIN USR_FDE_RO WITH PASSWORD = '$(SQL_AGENT_PASSWORD)';
END
GO

IF DATABASE_PRINCIPAL_ID(N'USR_FDE_RO') IS NULL
BEGIN
    CREATE USER USR_FDE_RO FOR LOGIN USR_FDE_RO;
END
GO

-- 4. Grant access ONLY to the semantic view, explicitly denying everything else
--    (plus append-only AgentAuditLog and OperationalInterventions without DELETE or raw dbo access).
GRANT SELECT ON FDE_VIEWS.VW_ACTIVE_FLEET TO USR_FDE_RO;
GRANT INSERT ON FDE_VIEWS.AgentAuditLog TO USR_FDE_RO;
DENY SELECT ON FDE_VIEWS.AgentAuditLog TO USR_FDE_RO;
GRANT SELECT, INSERT, UPDATE ON FDE_VIEWS.OperationalInterventions TO USR_FDE_RO;
DENY DELETE ON FDE_VIEWS.OperationalInterventions TO USR_FDE_RO;
IF OBJECT_ID(N'dbo.TBL_SC_FLEET_HIST_RAW', N'U') IS NOT NULL
BEGIN
    DENY SELECT ON dbo.TBL_SC_FLEET_HIST_RAW TO USR_FDE_RO;
END
DENY INSERT, UPDATE, DELETE, ALTER ON SCHEMA::dbo TO USR_FDE_RO;
GO

-- # About line 33 :
-- ON SCHEMA::dbo: The dbo (Database Owner) schema is the default folder structure where your python ingestion script just dumped the TBL_SC_FLEET_HIST_RAW table. This target applies the rules to every single table or view currently inside dbo, or any tables you might add there in the future.
