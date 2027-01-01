"""SQLite connection management and idempotent schema initialization (WAL mode)."""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS transactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    external_ref TEXT,
    source TEXT NOT NULL,
    feature_time REAL NOT NULL CHECK(feature_time >= 0),
    amount REAL NOT NULL CHECK(amount >= 0),
    features_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS risk_assessments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    transaction_id INTEGER NOT NULL,
    raw_rf_score REAL NOT NULL,
    supervised_score REAL NOT NULL,
    raw_anomaly_score REAL NOT NULL,
    anomaly_score REAL NOT NULL,
    risk_score REAL NOT NULL,
    risk_band TEXT NOT NULL CHECK(risk_band IN ('Low', 'Medium', 'High')),
    human_review_recommendation TEXT NOT NULL,
    outside_train_time_range INTEGER NOT NULL CHECK(outside_train_time_range IN (0, 1)),
    reason_codes_json TEXT NOT NULL,
    supervised_model_version TEXT NOT NULL,
    anomaly_model_version TEXT NOT NULL,
    risk_engine_version TEXT NOT NULL,
    supervised_weight REAL NOT NULL,
    anomaly_weight REAL NOT NULL,
    medium_threshold REAL NOT NULL,
    high_threshold REAL NOT NULL,
    is_calibrated_probability INTEGER NOT NULL CHECK(is_calibrated_probability = 0),
    score_type TEXT NOT NULL,
    scored_at TEXT NOT NULL,
    request_id TEXT,
    FOREIGN KEY (transaction_id) REFERENCES transactions(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_risk_assessments_transaction_id
    ON risk_assessments(transaction_id);

CREATE INDEX IF NOT EXISTS idx_risk_assessments_risk_band
    ON risk_assessments(risk_band);

CREATE INDEX IF NOT EXISTS idx_risk_assessments_scored_at
    ON risk_assessments(scored_at DESC);

CREATE INDEX IF NOT EXISTS idx_risk_assessments_risk_score
    ON risk_assessments(risk_score DESC);
"""


class DatabaseError(RuntimeError):
    """Sanitized wrapper for SQLite operational or I/O failures."""


@contextmanager
def get_connection(db_path: Path | str) -> Iterator[sqlite3.Connection]:
    """Open a configured SQLite connection (WAL, FKs on) and manage commit/rollback."""
    target = Path(db_path)
    conn: sqlite3.Connection | None = None
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(target), timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        yield conn
        conn.commit()
    except (sqlite3.Error, OSError) as exc:
        if conn is not None:
            conn.rollback()
        raise DatabaseError("SQLite database operation failed.") from exc
    except Exception:
        if conn is not None:
            conn.rollback()
        raise
    finally:
        if conn is not None:
            conn.close()


def initialize_database(db_path: Path | str) -> None:
    """Create SQLite tables and indexes idempotently."""
    with get_connection(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
