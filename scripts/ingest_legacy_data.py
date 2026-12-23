from pathlib import Path
import sys
# to read the csv file and also push directly into the db
import pandas as pd
# SQLAlchemy is a Python library that lets your Python code communicate 
# with a SQL database without having to write raw SQL for every operation
from sqlalchemy import event
from src.config import get_settings
from src.db import dispose_engines, get_engine

# __file__ is 'experiment/phase-0/ingest_legacy_data.py'
script_dir = Path(__file__).resolve().parent # points to experiment/phase-0
project_root = script_dir.parents[0] # climbs up 1 levels to project root
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

settings = get_settings()
data_path = project_root / "data" / "raw" / "dynamic_supply_chain_logistics_dataset.csv"

# 1. Load the raw dataset
print(f"Loading CSV from {data_path}...")
df = pd.read_csv(data_path)

# 2. Map clean columns to a messy 2000s legacy enterprise SQL schema
legacy_mapping = {
    'timestamp': 'TS_UTC',
    'vehicle_gps_latitude': 'V_LAT',
    'vehicle_gps_longitude': 'V_LON',
    'iot_temperature': 'IOT_TEMP_VAL_C',
    'cargo_condition_status': 'CGO_COND_CD',
    'risk_classification': 'RISK_CLS_TXT',
    'delay_probability': 'DELAY_PROB_DEC',
    'port_congestion_level': 'PRT_CNG_LVL',
    'route_risk_level': 'RT_RSK_IDX'
}

# Keep only the columns we mapped for this demo and rename them
df_legacy = df[list(legacy_mapping.keys())].rename(columns=legacy_mapping)

# Add a fake ingestion flag to make it look like an automated legacy system
df_legacy['SYS_INGEST_FLAG'] = 'Y'

# 3. Connect to Docker MSSQL Server (via centralized config and connection management)
print("Connecting to legacy MSSQL Database...")
# Use the pyodbc driver. (Ensure you have ODBC Driver 17 or 18 for SQL Server installed on your OS)
engine = get_engine("admin", settings=settings)

@event.listens_for(engine, "before_cursor_execute")
def _enable_fast_executemany(_conn, cursor, _statement, _parameters, _context, executemany):
    if executemany:
        cursor.fast_executemany = True

try:
    # 4. Ingest data into the messy table name
    table_name = 'TBL_SC_FLEET_HIST_RAW'
    print(f"Ingesting {len(df_legacy):,} rows into {table_name} (chunksize=1000). This may take a minute...")
    df_legacy.to_sql(
        table_name,
        engine,
        if_exists='replace',
        index=False,
        schema='dbo',
        chunksize=1000,
    )

    # Re-create geospatial index dropped by if_exists='replace'
    with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
        conn.exec_driver_sql("""
            IF NOT EXISTS (
                SELECT 1 FROM sys.indexes
                WHERE name = N'IX_TBL_SC_FLEET_HIST_RAW_COORDS'
                  AND object_id = OBJECT_ID(N'dbo.TBL_SC_FLEET_HIST_RAW')
            )
            CREATE NONCLUSTERED INDEX IX_TBL_SC_FLEET_HIST_RAW_COORDS
            ON dbo.TBL_SC_FLEET_HIST_RAW (V_LAT, V_LON)
            INCLUDE (IOT_TEMP_VAL_C, DELAY_PROB_DEC, PRT_CNG_LVL);
        """)

    print("✅ Legacy data ingestion complete!")
finally:
    dispose_engines()