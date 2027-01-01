"""Startup artifact loading and scoring orchestration reusing Day 3/4 ML code."""

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from creditguard.config import Settings
from creditguard.data.ulb_loader import ULB_FEATURE_COLUMNS
from creditguard.ml.artifacts import load_model_artifact
from creditguard.ml.risk_artifacts import load_risk_artifact, score_with_risk_artifacts
from creditguard.ml.risk_engine import RiskBandConfig, RiskWeights


class ModelUnavailableError(RuntimeError):
    """Raised when required Day 3 or Day 4 ML artifacts are not loaded or invalid."""


@dataclass(frozen=True)
class LoadedRiskEngineService:
    """Immutable bundle of validated Day 3 + Day 4 artifacts loaded once at startup."""

    supervised_artifact: dict[str, Any]
    risk_artifact: dict[str, Any]
    weights: RiskWeights
    bands: RiskBandConfig
    loaded_at_utc: str

    @property
    def supervised_model_version(self) -> str:
        return str(self.supervised_artifact["metadata"]["model_version"])

    @property
    def anomaly_model_version(self) -> str:
        return str(self.risk_artifact["metadata"]["anomaly_model_version"])

    @property
    def risk_engine_version(self) -> str:
        return str(self.risk_artifact["metadata"]["risk_engine_version"])

    def model_info(self) -> dict[str, Any]:
        """Return safe, honest metadata about loaded models, weights, and bands."""
        sup_meta = self.supervised_artifact["metadata"]
        risk_meta = self.risk_artifact["metadata"]
        norm_meta = risk_meta["normalizer"]
        return {
            "supervised_model": {
                "model_version": str(sup_meta["model_version"]),
                "model_key": str(sup_meta["model_key"]),
                "model_name": str(sup_meta["model_name"]),
                "training_variant": str(sup_meta["training_variant"]),
                "selected_threshold": float(sup_meta["selected_threshold"]),
                "score_type": str(sup_meta["score_type"]),
                "is_calibrated_probability": False,
            },
            "anomaly_model": {
                "anomaly_model_version": str(risk_meta["anomaly_model_version"]),
                "training_population": str(risk_meta["training_population"]),
                "score_type": str(risk_meta["anomaly_score_type"]),
                "normalization_method": str(norm_meta["method"]),
                "low_percentile": float(norm_meta["low_percentile"]),
                "high_percentile": float(norm_meta["high_percentile"]),
                "reference_sample_count": int(norm_meta["reference_sample_count"]),
                "is_calibrated_probability": False,
            },
            "risk_engine": {
                "risk_engine_version": str(risk_meta["risk_engine_version"]),
                "composite_score_type": str(risk_meta["composite_score_type"]),
                "weights": self.weights.to_dict(),
                "risk_bands": self.bands.to_dict(),
                "feature_count": len(risk_meta["feature_order"]),
                "feature_order": list(risk_meta["feature_order"]),
                "is_calibrated_probability": False,
            },
            "loaded_at_utc": self.loaded_at_utc,
        }

    def score_records(
        self,
        records: list[dict[str, Any]],
        *,
        source: str,
        request_id: str | None,
    ) -> list[dict[str, Any]]:
        """Score 1+ validated 30-feature records using the existing Day 4 scoring function."""
        feature_rows = [
            {col: float(rec["features"][col]) for col in ULB_FEATURE_COLUMNS}
            for rec in records
        ]
        df = pd.DataFrame(feature_rows, columns=list(ULB_FEATURE_COLUMNS))
        df.index = pd.RangeIndex(start=0, stop=len(df))

        scored_df = score_with_risk_artifacts(
            self.supervised_artifact,
            self.risk_artifact,
            df,
            weights=self.weights,
            bands=self.bands,
            include_reason_codes=True,
        )

        now_utc = datetime.now(tz=UTC).isoformat()
        results: list[dict[str, Any]] = []
        for idx, rec in enumerate(records):
            row = scored_df.iloc[idx]
            results.append(
                {
                    "external_ref": rec.get("external_ref"),
                    "source": source,
                    "features": feature_rows[idx],
                    "created_at": now_utc,
                    "raw_rf_score": float(row["raw_rf_score"]),
                    "supervised_score": float(row["supervised_score"]),
                    "raw_anomaly_score": float(row["raw_anomaly_score"]),
                    "anomaly_score": float(row["anomaly_score"]),
                    "risk_score": float(row["risk_score"]),
                    "risk_band": str(row["risk_band"]),
                    "human_review_recommendation": str(row["human_review_recommendation"]),
                    "outside_train_time_range": bool(row["outside_train_time_range"]),
                    "reason_codes": list(row["reason_codes"]),
                    "supervised_model_version": self.supervised_model_version,
                    "anomaly_model_version": self.anomaly_model_version,
                    "risk_engine_version": self.risk_engine_version,
                    "supervised_weight": float(self.weights.supervised_weight),
                    "anomaly_weight": float(self.weights.anomaly_weight),
                    "medium_threshold": float(self.bands.medium_threshold),
                    "high_threshold": float(self.bands.high_threshold),
                    "is_calibrated_probability": False,
                    "score_type": str(row["score_type"]),
                    "scored_at": now_utc,
                    "request_id": request_id,
                }
            )
        return results


def load_risk_engine_service(settings: Settings) -> LoadedRiskEngineService:
    """Load and validate Day 3 + Day 4 artifacts once against Settings."""
    sup_artifact = load_model_artifact(settings.supervised_artifact_path)
    risk_artifact = load_risk_artifact(settings.risk_artifact_path)

    sup_order = list(sup_artifact["metadata"]["feature_order"])
    risk_order = list(risk_artifact["metadata"]["feature_order"])
    expected_order = list(ULB_FEATURE_COLUMNS)
    if sup_order != expected_order or risk_order != expected_order:
        raise ValueError("Loaded artifact feature_order does not match canonical 30 ULB features.")

    artifact_weights = risk_artifact["metadata"]["risk_weights"]
    if (
        abs(float(artifact_weights["supervised_weight"]) - settings.weight_rf) > 1e-6
        or abs(float(artifact_weights["anomaly_weight"]) - settings.weight_iso) > 1e-6
    ):
        raise ValueError(
            "Configured risk weights do not match loaded artifact metadata "
            f"(config=({settings.weight_rf}, {settings.weight_iso}), "
            f"artifact=({artifact_weights['supervised_weight']}, "
            f"{artifact_weights['anomaly_weight']}))."
        )

    artifact_bands = risk_artifact["metadata"]["risk_bands"]
    if (
        abs(float(artifact_bands["medium_threshold"]) - settings.medium_risk_threshold) > 1e-6
        or abs(float(artifact_bands["high_threshold"]) - settings.high_risk_threshold) > 1e-6
    ):
        raise ValueError(
            "Configured risk band thresholds do not match loaded artifact metadata "
            f"(config=({settings.medium_risk_threshold}, {settings.high_risk_threshold}), "
            f"artifact=({artifact_bands['medium_threshold']}, "
            f"{artifact_bands['high_threshold']}))."
        )

    weights = RiskWeights(
        supervised_weight=settings.weight_rf,
        anomaly_weight=settings.weight_iso,
    )
    bands = RiskBandConfig(
        medium_threshold=settings.medium_risk_threshold,
        high_threshold=settings.high_risk_threshold,
    )
    return LoadedRiskEngineService(
        supervised_artifact=sup_artifact,
        risk_artifact=risk_artifact,
        weights=weights,
        bands=bands,
        loaded_at_utc=datetime.now(tz=UTC).isoformat(),
    )
