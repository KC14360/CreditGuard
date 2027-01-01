"""Parameterized SQLite repository for transactions and risk assessments."""

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from creditguard.db.database import get_connection
from creditguard.ml.risk_engine import VALID_RISK_BANDS

_INSERT_TRANSACTION_SQL = """
INSERT INTO transactions (external_ref, source, feature_time, amount, features_json, created_at)
VALUES (?, ?, ?, ?, ?, ?)
"""

_INSERT_ASSESSMENT_SQL = """
INSERT INTO risk_assessments (
    transaction_id,
    raw_rf_score,
    supervised_score,
    raw_anomaly_score,
    anomaly_score,
    risk_score,
    risk_band,
    human_review_recommendation,
    outside_train_time_range,
    reason_codes_json,
    supervised_model_version,
    anomaly_model_version,
    risk_engine_version,
    supervised_weight,
    anomaly_weight,
    medium_threshold,
    high_threshold,
    is_calibrated_probability,
    score_type,
    scored_at,
    request_id
)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""

_BASE_SELECT_SQL = """
SELECT
    t.id AS transaction_id,
    t.external_ref,
    t.source,
    t.feature_time,
    t.amount,
    t.features_json,
    t.created_at,
    ra.id AS assessment_id,
    ra.raw_rf_score,
    ra.supervised_score,
    ra.raw_anomaly_score,
    ra.anomaly_score,
    ra.risk_score,
    ra.risk_band,
    ra.human_review_recommendation,
    ra.outside_train_time_range,
    ra.reason_codes_json,
    ra.supervised_model_version,
    ra.anomaly_model_version,
    ra.risk_engine_version,
    ra.supervised_weight,
    ra.anomaly_weight,
    ra.medium_threshold,
    ra.high_threshold,
    ra.is_calibrated_probability,
    ra.score_type,
    ra.scored_at,
    ra.request_id
FROM transactions AS t
INNER JOIN risk_assessments AS ra
    ON ra.id = (
        SELECT ra2.id
        FROM risk_assessments AS ra2
        WHERE ra2.transaction_id = t.id
        ORDER BY ra2.id DESC
        LIMIT 1
    )
"""


@dataclass(frozen=True)
class PersistedAssessment:
    """Immutable record combining persisted transaction features and risk assessment."""

    transaction_id: int
    assessment_id: int
    external_ref: str | None
    source: str
    feature_time: float
    amount: float
    features: dict[str, float]
    created_at: str
    raw_rf_score: float
    supervised_score: float
    raw_anomaly_score: float
    anomaly_score: float
    risk_score: float
    risk_band: str
    human_review_recommendation: str
    outside_train_time_range: bool
    reason_codes: list[dict[str, Any]]
    supervised_model_version: str
    anomaly_model_version: str
    risk_engine_version: str
    supervised_weight: float
    anomaly_weight: float
    medium_threshold: float
    high_threshold: float
    is_calibrated_probability: bool
    score_type: str
    scored_at: str
    request_id: str | None


def _row_to_record(row: sqlite3.Row) -> PersistedAssessment:
    """Map a joined SQLite row cleanly to a PersistedAssessment dataclass."""
    return PersistedAssessment(
        transaction_id=int(row["transaction_id"]),
        assessment_id=int(row["assessment_id"]),
        external_ref=row["external_ref"],
        source=str(row["source"]),
        feature_time=float(row["feature_time"]),
        amount=float(row["amount"]),
        features=json.loads(str(row["features_json"])),
        created_at=str(row["created_at"]),
        raw_rf_score=float(row["raw_rf_score"]),
        supervised_score=float(row["supervised_score"]),
        raw_anomaly_score=float(row["raw_anomaly_score"]),
        anomaly_score=float(row["anomaly_score"]),
        risk_score=float(row["risk_score"]),
        risk_band=str(row["risk_band"]),
        human_review_recommendation=str(row["human_review_recommendation"]),
        outside_train_time_range=bool(row["outside_train_time_range"]),
        reason_codes=json.loads(str(row["reason_codes_json"])),
        supervised_model_version=str(row["supervised_model_version"]),
        anomaly_model_version=str(row["anomaly_model_version"]),
        risk_engine_version=str(row["risk_engine_version"]),
        supervised_weight=float(row["supervised_weight"]),
        anomaly_weight=float(row["anomaly_weight"]),
        medium_threshold=float(row["medium_threshold"]),
        high_threshold=float(row["high_threshold"]),
        is_calibrated_probability=bool(row["is_calibrated_probability"]),
        score_type=str(row["score_type"]),
        scored_at=str(row["scored_at"]),
        request_id=row["request_id"],
    )


def _insert_pair(conn: sqlite3.Connection, item: dict[str, Any]) -> PersistedAssessment:
    """Insert one transaction and its risk assessment inside an open transaction."""
    features_json = json.dumps(item["features"], allow_nan=False)
    reason_codes_json = json.dumps(item["reason_codes"], allow_nan=False)

    tx_cursor = conn.execute(
        _INSERT_TRANSACTION_SQL,
        (
            item["external_ref"],
            item["source"],
            float(item["features"]["Time"]),
            float(item["features"]["Amount"]),
            features_json,
            item["created_at"],
        ),
    )
    transaction_id = int(tx_cursor.lastrowid)

    ra_cursor = conn.execute(
        _INSERT_ASSESSMENT_SQL,
        (
            transaction_id,
            float(item["raw_rf_score"]),
            float(item["supervised_score"]),
            float(item["raw_anomaly_score"]),
            float(item["anomaly_score"]),
            float(item["risk_score"]),
            str(item["risk_band"]),
            str(item["human_review_recommendation"]),
            1 if item["outside_train_time_range"] else 0,
            reason_codes_json,
            str(item["supervised_model_version"]),
            str(item["anomaly_model_version"]),
            str(item["risk_engine_version"]),
            float(item["supervised_weight"]),
            float(item["anomaly_weight"]),
            float(item["medium_threshold"]),
            float(item["high_threshold"]),
            0,
            str(item["score_type"]),
            str(item["scored_at"]),
            item["request_id"],
        ),
    )
    assessment_id = int(ra_cursor.lastrowid)

    return PersistedAssessment(
        transaction_id=transaction_id,
        assessment_id=assessment_id,
        external_ref=item["external_ref"],
        source=str(item["source"]),
        feature_time=float(item["features"]["Time"]),
        amount=float(item["features"]["Amount"]),
        features=dict(item["features"]),
        created_at=str(item["created_at"]),
        raw_rf_score=float(item["raw_rf_score"]),
        supervised_score=float(item["supervised_score"]),
        raw_anomaly_score=float(item["raw_anomaly_score"]),
        anomaly_score=float(item["anomaly_score"]),
        risk_score=float(item["risk_score"]),
        risk_band=str(item["risk_band"]),
        human_review_recommendation=str(item["human_review_recommendation"]),
        outside_train_time_range=bool(item["outside_train_time_range"]),
        reason_codes=list(item["reason_codes"]),
        supervised_model_version=str(item["supervised_model_version"]),
        anomaly_model_version=str(item["anomaly_model_version"]),
        risk_engine_version=str(item["risk_engine_version"]),
        supervised_weight=float(item["supervised_weight"]),
        anomaly_weight=float(item["anomaly_weight"]),
        medium_threshold=float(item["medium_threshold"]),
        high_threshold=float(item["high_threshold"]),
        is_calibrated_probability=False,
        score_type=str(item["score_type"]),
        scored_at=str(item["scored_at"]),
        request_id=item["request_id"],
    )


class TransactionRepository:
    """Thread-safe parameterized SQLite repository using short-lived WAL connections."""

    def __init__(self, db_path: Path | str) -> None:
        self._db_path = Path(db_path)

    def save_scored_transaction(self, item: dict[str, Any]) -> PersistedAssessment:
        """Persist a single transaction and its risk assessment atomically."""
        with get_connection(self._db_path) as conn:
            return _insert_pair(conn, item)

    def save_scored_batch(self, items: list[dict[str, Any]]) -> list[PersistedAssessment]:
        """Persist a batch of transactions and assessments in a single atomic transaction."""
        with get_connection(self._db_path) as conn:
            return [_insert_pair(conn, item) for item in items]

    def list_transactions(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        risk_band: str | None = None,
    ) -> tuple[list[PersistedAssessment], int]:
        """Return paginated scored transactions and total count matching optional band filter."""
        params: list[Any] = []
        where_clause = ""
        if risk_band is not None:
            if risk_band not in VALID_RISK_BANDS:
                raise ValueError(f"Invalid risk_band filter: {risk_band!r}.")
            where_clause = " WHERE ra.risk_band = ?"
            params.append(risk_band)

        count_sql = (
            "SELECT COUNT(*) AS total FROM transactions AS t "
            "INNER JOIN risk_assessments AS ra ON ra.id = ("
            "  SELECT ra2.id FROM risk_assessments AS ra2 "
            "  WHERE ra2.transaction_id = t.id ORDER BY ra2.id DESC LIMIT 1"
            ")"
            + where_clause
        )
        list_sql = (
            _BASE_SELECT_SQL
            + where_clause
            + " ORDER BY t.id DESC LIMIT ? OFFSET ?"
        )

        with get_connection(self._db_path) as conn:
            total = int(conn.execute(count_sql, tuple(params)).fetchone()["total"])
            rows = conn.execute(list_sql, (*params, int(limit), int(offset))).fetchall()
        return [_row_to_record(row) for row in rows], total

    def get_transaction_detail(self, transaction_id: int) -> PersistedAssessment | None:
        """Return one scored transaction and its 30 persisted features, or None if missing."""
        query = _BASE_SELECT_SQL + " WHERE t.id = ?"
        with get_connection(self._db_path) as conn:
            row = conn.execute(query, (int(transaction_id),)).fetchone()
        return None if row is None else _row_to_record(row)

    def get_dashboard_summary(self) -> dict[str, Any]:
        """Aggregate persisted scoring counts, band totals, averages, and top reason codes."""
        with get_connection(self._db_path) as conn:
            totals_row = conn.execute(
                "SELECT COUNT(*) AS total_tx FROM transactions"
            ).fetchone()
            agg_row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_assessments,
                    AVG(risk_score) AS avg_risk_score,
                    MAX(risk_score) AS max_risk_score,
                    AVG(supervised_score) AS avg_supervised_score,
                    AVG(anomaly_score) AS avg_anomaly_score,
                    COALESCE(SUM(outside_train_time_range), 0) AS outside_time_count,
                    MAX(scored_at) AS latest_scored_at
                FROM risk_assessments
                """
            ).fetchone()
            band_rows = conn.execute(
                "SELECT risk_band, COUNT(*) AS cnt FROM risk_assessments GROUP BY risk_band"
            ).fetchall()
            reason_rows = conn.execute(
                "SELECT reason_codes_json FROM risk_assessments"
            ).fetchall()

        band_counts = {band: 0 for band in VALID_RISK_BANDS}
        for row in band_rows:
            band_name = str(row["risk_band"])
            if band_name in band_counts:
                band_counts[band_name] = int(row["cnt"])

        reason_counts: dict[str, int] = {}
        for row in reason_rows:
            entries = json.loads(str(row["reason_codes_json"]))
            for entry in entries:
                code = str(entry["code"])
                reason_counts[code] = reason_counts.get(code, 0) + 1
        top_reason_codes = [
            {"code": code, "count": count}
            for code, count in sorted(reason_counts.items(), key=lambda pair: (-pair[1], pair[0]))
        ]

        def _round_opt(val: Any) -> float | None:
            return None if val is None else round(float(val), 6)

        return {
            "total_transactions": int(totals_row["total_tx"]),
            "total_assessments": int(agg_row["total_assessments"]),
            "band_counts": band_counts,
            "average_risk_score": _round_opt(agg_row["avg_risk_score"]),
            "max_risk_score": _round_opt(agg_row["max_risk_score"]),
            "average_supervised_score": _round_opt(agg_row["avg_supervised_score"]),
            "average_anomaly_score": _round_opt(agg_row["avg_anomaly_score"]),
            "outside_train_time_range_count": int(agg_row["outside_time_count"]),
            "top_reason_codes": top_reason_codes,
            "latest_scored_at": agg_row["latest_scored_at"],
        }
