"""
etl.py
------
Extracts raw Indian Railways delay data (data/raw/ir_train.csv), cleans it in
chunks, and loads it into PostgreSQL table `train_journeys`.

Usage:
    python src/etl.py
"""

import io
import os
import sys
import pandas as pd
import psycopg2
from dotenv import load_dotenv

DEFAULT_CSV_PATH = os.path.join(
    os.path.dirname(__file__), "..", "data", "raw", "ir_train.csv"
)

TABLE_COLUMNS = [
    "journey_id", "train_number", "train_type", "departure_date",
    "year", "month", "day_of_week", "departure_hour",
    "is_weekend", "is_night_departure", "is_peak_hour", "is_festival_season",
    "season", "zone", "zone_abbr",
    "source_station_category", "destination_station_category",
    "distance_km", "num_scheduled_stops", "scheduled_travel_hours",
    "track_doubled", "is_hdn_route", "traction_type", "is_electrified",
    "psr_count", "is_circular_route", "is_monsoon_season", "is_fog_risk",
    "fog_risk_score", "zone_fog_index", "zone_congestion_index",
    "season_severity_score", "loco_age_years", "coach_age_years",
    "has_lhb_coaches", "is_rake_shared", "maintenance_score",
    "seat_utilisation_pct", "is_overloaded", "late_incoming_rake",
    "is_special_train", "route_historical_ontime_pct",
    "primary_delay_cause", "delay_minutes", "is_delayed",
]

CREATE_TABLE_SQL = """
DROP TABLE IF EXISTS train_journeys CASCADE;

CREATE TABLE train_journeys (
    journey_id                    VARCHAR(20) PRIMARY KEY,
    train_number                  VARCHAR(10) NOT NULL,
    train_type                    VARCHAR(50) NOT NULL,
    departure_date                DATE NOT NULL,
    year                          SMALLINT NOT NULL,
    month                         SMALLINT NOT NULL,
    day_of_week                   SMALLINT NOT NULL,
    departure_hour                SMALLINT NOT NULL,
    is_weekend                    SMALLINT NOT NULL,
    is_night_departure            SMALLINT NOT NULL,
    is_peak_hour                  SMALLINT NOT NULL,
    is_festival_season            SMALLINT NOT NULL,
    season                        VARCHAR(20) NOT NULL,
    zone                          VARCHAR(60) NOT NULL,
    zone_abbr                     VARCHAR(10) NOT NULL,
    source_station_category       VARCHAR(5) NOT NULL,
    destination_station_category  VARCHAR(5) NOT NULL,
    distance_km                   INTEGER NOT NULL,
    num_scheduled_stops           SMALLINT NOT NULL,
    scheduled_travel_hours        NUMERIC(6, 2) NOT NULL,
    track_doubled                 SMALLINT NOT NULL,
    is_hdn_route                  SMALLINT NOT NULL,
    traction_type                 VARCHAR(30) NOT NULL,
    is_electrified                SMALLINT NOT NULL,
    psr_count                     SMALLINT NOT NULL,
    is_circular_route             SMALLINT NOT NULL,
    is_monsoon_season             SMALLINT NOT NULL,
    is_fog_risk                   SMALLINT NOT NULL,
    fog_risk_score                NUMERIC(5, 3) NOT NULL,
    zone_fog_index                NUMERIC(5, 3) NOT NULL,
    zone_congestion_index         NUMERIC(5, 3) NOT NULL,
    season_severity_score         NUMERIC(5, 3) NOT NULL,
    loco_age_years                NUMERIC(5, 1) NOT NULL,
    coach_age_years               NUMERIC(5, 1) NOT NULL,
    has_lhb_coaches               SMALLINT NOT NULL,
    is_rake_shared                SMALLINT NOT NULL,
    maintenance_score             NUMERIC(4, 1) NOT NULL,
    seat_utilisation_pct          NUMERIC(6, 1) NOT NULL,
    is_overloaded                 SMALLINT NOT NULL,
    late_incoming_rake            SMALLINT NOT NULL,
    is_special_train              SMALLINT NOT NULL,
    route_historical_ontime_pct   NUMERIC(5, 1) NOT NULL,
    primary_delay_cause           VARCHAR(50) NOT NULL,
    delay_minutes                 INTEGER NOT NULL,
    is_delayed                    SMALLINT NOT NULL
);
"""

INDEX_SQL = """
CREATE INDEX idx_journeys_zone       ON train_journeys (zone, zone_abbr);
CREATE INDEX idx_journeys_season     ON train_journeys (season);
CREATE INDEX idx_journeys_month      ON train_journeys (year, month);
CREATE INDEX idx_journeys_train_type ON train_journeys (train_type);
"""


def load_db_config() -> dict:
    """Load PostgreSQL connection settings from .env / environment variables."""
    load_dotenv()
    required = ["DB_HOST", "DB_PORT", "DB_NAME", "DB_USER", "DB_PASSWORD"]
    missing = [key for key in required if not os.getenv(key)]
    if missing:
        raise EnvironmentError(
            f"Missing required DB environment variables: {', '.join(missing)}. "
            "Copy .env.example to .env and fill in your values."
        )
    return {
        "host": os.environ["DB_HOST"],
        "port": int(os.environ["DB_PORT"]),
        "dbname": os.environ["DB_NAME"],
        "user": os.environ["DB_USER"],
        "password": os.environ["DB_PASSWORD"],
    }


def clean_chunk(df: pd.DataFrame, seen_ids: set) -> tuple[pd.DataFrame, int]:
    """Clean one CSV chunk and filter out invalid or duplicate rows."""
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]

    # Strip whitespace from text columns
    text_cols = [
        "journey_id", "train_number", "train_type", "season",
        "zone", "zone_abbr", "source_station_category",
        "destination_station_category", "traction_type", "primary_delay_cause",
    ]
    for col in text_cols:
        df[col] = df[col].astype(str).str.strip()

    # Parse departure date and drop rows with missing keys or bad dates
    df["departure_date"] = pd.to_datetime(df["departure_date"], errors="coerce").dt.date
    before = len(df)
    df = df.dropna(subset=["journey_id", "departure_date", "zone", "season", "train_type"])

    # Keep only valid calendar months and non-negative delays
    df = df[df["month"].between(1, 12) & (df["delay_minutes"] >= 0)]

    # Deduplicate within this chunk and across prior chunks
    df = df.drop_duplicates(subset=["journey_id"])
    df = df[~df["journey_id"].isin(seen_ids)]
    seen_ids.update(df["journey_id"].tolist())

    # Align exact column order for PostgreSQL COPY
    df = df[TABLE_COLUMNS]
    dropped = before - len(df)
    return df, dropped


def copy_chunk_to_postgres(cur, df: pd.DataFrame) -> None:
    """Stream a cleaned DataFrame chunk into PostgreSQL using COPY."""
    buffer = io.StringIO()
    df.to_csv(buffer, index=False, header=False)
    buffer.seek(0)
    cols = ", ".join(TABLE_COLUMNS)
    cur.copy_expert(f"COPY train_journeys ({cols}) FROM STDIN WITH (FORMAT CSV)", buffer)


def run_etl(csv_path: str = DEFAULT_CSV_PATH, chunk_size: int = 100_000) -> None:
    """Run Extract -> Clean/Transform -> Load into PostgreSQL."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Raw CSV not found at: {csv_path}")

    db_cfg = load_db_config()
    conn = psycopg2.connect(**db_cfg)
    seen_ids: set = set()
    total_loaded = 0
    total_dropped = 0

    try:
        with conn:
            with conn.cursor() as cur:
                print("[etl] Creating table train_journeys...")
                cur.execute(CREATE_TABLE_SQL)

                print(f"[etl] Reading and loading {csv_path} in chunks of {chunk_size:,}...")
                for idx, chunk in enumerate(
                    pd.read_csv(csv_path, chunksize=chunk_size, low_memory=False), start=1
                ):
                    cleaned, dropped = clean_chunk(chunk, seen_ids)
                    copy_chunk_to_postgres(cur, cleaned)
                    total_loaded += len(cleaned)
                    total_dropped += dropped
                    print(
                        f"  Chunk {idx:>2}: loaded {len(cleaned):,} rows "
                        f"(dropped {dropped:,}, total {total_loaded:,})"
                    )

                print("[etl] Creating indexes...")
                cur.execute(INDEX_SQL)

        # Verify loaded counts in PostgreSQL
        with conn.cursor() as cur:
            cur.execute("""
                SELECT
                    COUNT(*),
                    MIN(departure_date),
                    MAX(departure_date),
                    SUM(is_delayed),
                    ROUND(AVG(delay_minutes), 2)
                FROM train_journeys;
            """)
            count, min_dt, max_dt, delayed, avg_delay = cur.fetchone()

        print("\n[etl] === LOAD VERIFICATION ===")
        print(f"  Rows in PostgreSQL : {count:,} (dropped during cleaning: {total_dropped:,})")
        print(f"  Date range         : {min_dt} to {max_dt}")
        print(f"  Delayed (>15 min)  : {delayed:,} ({delayed / count * 100:.2f}%)")
        print(f"  Average delay      : {avg_delay} min")
    finally:
        conn.close()


if __name__ == "__main__":
    try:
        run_etl()
    except Exception as exc:
        print(f"[etl] ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
