from pathlib import Path
import sqlite3
from contextlib import closing

import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parent

DB_PATH = BASE_DIR / "data" / "tataplay.db"

START_DATE = "2025-10-01"
CUTOFF_DATE = "2026-03-31"

numeric_features = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]
categorical_features = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]
FEATURE_COLUMNS = (numeric_features + categorical_features)

def build_features(subscriber_id=None):
    """Build subscriber features from SQLite recharge history."""

    query = """
        WITH recharge_features AS (
            SELECT
                subscriber_id,

                SUM(
                    CASE
                        WHEN status = 'success' THEN 1
                        ELSE 0
                    END
                ) AS n_success_6m,

                SUM(
                    CASE
                        WHEN status = 'failed' THEN 1
                        ELSE 0
                    END
                ) AS n_failed_6m,

                MAX(
                    CASE
                        WHEN status = 'success'
                        THEN DATE(recharge_date)
                    END
                ) AS last_success_date

            FROM recharges

            WHERE DATE(recharge_date)
                BETWEEN ? AND ?

            GROUP BY subscriber_id
        )

        SELECT
            s.*,

            COALESCE(r.n_success_6m, 0)
                AS n_success_6m,

            COALESCE(r.n_failed_6m, 0)
                AS n_failed_6m,

            CAST(
                JULIANDAY(?) -
                JULIANDAY(r.last_success_date)
                AS INTEGER
            ) AS recency_days

        FROM subscribers AS s

        LEFT JOIN recharge_features AS r
            ON s.subscriber_id = r.subscriber_id
    """
    params = [START_DATE, CUTOFF_DATE, CUTOFF_DATE]
    if subscriber_id is not None:

        query += " WHERE s.subscriber_id = ?"

        params.append(subscriber_id)

    query += " ORDER BY s.rowid"

    if not DB_PATH.exists():
        raise FileNotFoundError(DB_PATH)
    with closing(sqlite3.connect(DB_PATH)) as conn:
        data = pd.read_sql_query(
            query,
            conn,
            params=params
        )

    data = data.replace({None: np.nan})
    data[["n_success_6m", "n_failed_6m"]] = (
        data[["n_success_6m", "n_failed_6m"]]
        .fillna(0)
        .astype(int)
    )
    return data




