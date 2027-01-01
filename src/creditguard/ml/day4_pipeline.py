"""End-to-end Day 4 Isolation Forest and combined risk-engine pipeline."""

import hashlib
import time
import warnings
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from creditguard.data.splitter import (
    build_split_summary,
    split_chronologically,
    verify_chronological_split,
)
from creditguard.data.ulb_loader import (
    ULB_FEATURE_COLUMNS,
    ULB_TARGET_COLUMN,
    compute_file_provenance,
    load_ulb_dataset,
)
from creditguard.ml.anomaly import (
    ANOMALY_MODEL_VERSION,
    ANOMALY_SCORE_TYPE,
    DEFAULT_ANOMALY_HIGH_PERCENTILE,
    DEFAULT_ANOMALY_LOW_PERCENTILE,
    DEFAULT_ISO_MAX_SAMPLES,
    DEFAULT_ISO_N_ESTIMATORS,
    REFERENCE_POPULATION_TRAIN_LEGIT,
    build_isolation_forest_pipeline,
    compute_distribution_summary,
    extract_legitimate_training_features,
    fit_anomaly_normalizer,
    fit_feature_reference_stats,
    normalize_anomaly_scores,
    score_raw_anomaly,
)
from creditguard.ml.artifacts import load_model_artifact, predict_with_artifact
from creditguard.ml.evaluation import compute_binary_metrics
from creditguard.ml.features import ORIGINAL_ROW_ID_COLUMN, extract_features_and_metadata
from creditguard.ml.models import DEFAULT_RANDOM_STATE, describe_pipeline_config
from creditguard.ml.pipeline import _build_environment_info, _write_json
from creditguard.ml.risk_artifacts import RISK_ENGINE_VERSION, save_risk_artifact
from creditguard.ml.risk_engine import (
    COMPOSITE_SCORE_TYPE,
    SUPERVISED_RESCALED_SCORE_TYPE,
    VALID_RISK_BANDS,
    RiskBandConfig,
    RiskWeights,
    score_transactions_with_risk_engine,
)


@dataclass(frozen=True)
class Day4PipelineResult:
    """Paths and key summaries returned by run_day4_pipeline."""

    artifact_path: Path
    manifest_path: Path
    anomaly_report_path: Path
    risk_engine_report_path: Path
    validation_summary: dict[str, Any]
    test_summary: dict[str, Any]


def _file_sha256(path: Path) -> str:
    """Compute SHA-256 of a local file."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _ranking_metrics_0_100(y_true: np.ndarray, scores_0_100: np.ndarray) -> dict[str, float]:
    """Compute AP and ROC-AUC on a 0–100 score array without changing rank order."""
    positives = int((y_true == 1).sum())
    unique_classes = set(np.unique(y_true).tolist())
    ap = float(average_precision_score(y_true, scores_0_100)) if positives > 0 else 0.0
    roc = float(roc_auc_score(y_true, scores_0_100)) if unique_classes == {0, 1} else 0.0
    return {
        "average_precision": round(ap, 6),
        "roc_auc": round(roc, 6),
    }


def _summarize_anomaly_split(
    y_true: np.ndarray,
    raw_scores: np.ndarray,
    norm_scores: np.ndarray,
) -> dict[str, Any]:
    """Summarize anomaly score distributions and ranking metrics for one split."""
    legit_mask = y_true == 0
    fraud_mask = y_true == 1
    ranking = _ranking_metrics_0_100(y_true, norm_scores)
    return {
        "row_count": int(len(y_true)),
        "fraud_count": int(fraud_mask.sum()),
        "legitimate_count": int(legit_mask.sum()),
        "raw_anomaly_distribution_all": compute_distribution_summary(raw_scores),
        "normalized_anomaly_distribution_all": compute_distribution_summary(norm_scores),
        "normalized_anomaly_distribution_legitimate": (
            compute_distribution_summary(norm_scores[legit_mask])
            if bool(legit_mask.any())
            else None
        ),
        "normalized_anomaly_distribution_fraud": (
            compute_distribution_summary(norm_scores[fraud_mask])
            if bool(fraud_mask.any())
            else None
        ),
        "average_precision": ranking["average_precision"],
        "roc_auc": ranking["roc_auc"],
    }


def _summarize_risk_band_metrics(
    y_true: np.ndarray,
    scored_df: pd.DataFrame,
    bands: RiskBandConfig,
) -> dict[str, Any]:
    """Compute band counts, fraud capture, reason-code counts, and threshold slices."""
    total_rows = int(len(y_true))
    total_fraud = int((y_true == 1).sum())
    band_counts: dict[str, int] = {}
    band_details: dict[str, dict[str, Any]] = {}

    for band in VALID_RISK_BANDS:
        mask = (scored_df["risk_band"] == band).to_numpy(dtype=bool)
        count = int(mask.sum())
        fraud_in_band = int((y_true[mask] == 1).sum()) if count > 0 else 0
        band_counts[band] = count
        band_details[band] = {
            "row_count": count,
            "share_of_split": round(count / total_rows, 6) if total_rows > 0 else 0.0,
            "fraud_count": fraud_in_band,
            "legitimate_count": count - fraud_in_band,
            "observed_fraud_rate": round(fraud_in_band / count, 6) if count > 0 else 0.0,
            "share_of_total_fraud": (
                round(fraud_in_band / total_fraud, 6) if total_fraud > 0 else 0.0
            ),
        }

    risk_scores = scored_df["risk_score"].to_numpy(dtype=np.float64, copy=False)
    sup_scores = scored_df["supervised_score"].to_numpy(dtype=np.float64, copy=False)
    anom_scores = scored_df["anomaly_score"].to_numpy(dtype=np.float64, copy=False)

    ranking_combined = _ranking_metrics_0_100(y_true, risk_scores)
    ranking_sup = _ranking_metrics_0_100(y_true, sup_scores)
    ranking_anom = _ranking_metrics_0_100(y_true, anom_scores)

    med_or_high = compute_binary_metrics(
        y_true,
        risk_scores / 100.0,
        threshold=bands.medium_threshold / 100.0,
    )
    med_or_high["threshold"] = round(float(bands.medium_threshold), 6)
    med_or_high["score_type"] = COMPOSITE_SCORE_TYPE
    high_only = compute_binary_metrics(
        y_true,
        risk_scores / 100.0,
        threshold=bands.high_threshold / 100.0,
    )
    high_only["threshold"] = round(float(bands.high_threshold), 6)
    high_only["score_type"] = COMPOSITE_SCORE_TYPE

    spearman_corr = float(pd.Series(sup_scores).corr(pd.Series(anom_scores), method="spearman"))
    if not np.isfinite(spearman_corr):
        spearman_corr = 0.0

    reason_counts: dict[str, int] = {}
    for code_list in scored_df["reason_codes"]:
        for entry in code_list:
            code = str(entry["code"])
            reason_counts[code] = reason_counts.get(code, 0) + 1
    reason_counts_sorted = dict(
        sorted(reason_counts.items(), key=lambda pair: (-pair[1], pair[0]))
    )

    return {
        "row_count": total_rows,
        "fraud_count": total_fraud,
        "risk_score_distribution_all": compute_distribution_summary(risk_scores),
        "risk_score_distribution_fraud": (
            compute_distribution_summary(risk_scores[y_true == 1]) if total_fraud > 0 else None
        ),
        "supervised_ranking": ranking_sup,
        "anomaly_ranking": ranking_anom,
        "combined_ranking": ranking_combined,
        "spearman_supervised_vs_anomaly": round(spearman_corr, 6),
        "band_counts": band_counts,
        "band_details": band_details,
        "escalation_medium_or_high": med_or_high,
        "escalation_high_only": high_only,
        "outside_train_time_range_count": int(scored_df["outside_train_time_range"].sum()),
        "reason_code_counts": reason_counts_sorted,
    }


def run_day4_pipeline(
    dataset_path: Path | str,
    supervised_artifact_path: Path | str,
    models_dir: Path | str,
    reports_dir: Path | str,
    *,
    display_path: str = "data/raw/creditcard.csv",
    random_state: int = DEFAULT_RANDOM_STATE,
    n_estimators: int = DEFAULT_ISO_N_ESTIMATORS,
    max_samples: int | str = DEFAULT_ISO_MAX_SAMPLES,
    low_percentile: float = DEFAULT_ANOMALY_LOW_PERCENTILE,
    high_percentile: float = DEFAULT_ANOMALY_HIGH_PERCENTILE,
    weights: RiskWeights | None = None,
    bands: RiskBandConfig | None = None,
    n_jobs: int = -1,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> Day4PipelineResult:
    """Execute Day 4 legitimate-only Isolation Forest and combined risk-engine workflow."""
    dataset_file = Path(dataset_path)
    sup_artifact_file = Path(supervised_artifact_path)
    sup_sha_before = _file_sha256(sup_artifact_file)
    supervised_artifact = load_model_artifact(sup_artifact_file)
    rf_threshold = float(supervised_artifact["metadata"]["selected_threshold"])

    provenance = compute_file_provenance(dataset_file, display_path=display_path)
    df, _ = load_ulb_dataset(dataset_file, strict_quality=True)

    split = split_chronologically(
        df,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        group_boundary_timestamps=True,
    )
    verification = verify_chronological_split(split, df)
    if not verification["all_checks_passed"]:
        raise RuntimeError(f"Chronological split verification failed: {verification}")
    split_summary = build_split_summary(split, df)

    # Extract strictly legitimate training rows (Class == 0) for Isolation Forest.
    x_train_legit, train_legit_ids, legit_stats = extract_legitimate_training_features(split.train)
    x_train_all, y_train_all, train_all_ids = extract_features_and_metadata(split.train)
    x_val, y_val, val_ids = extract_features_and_metadata(split.validation)
    x_test, y_test, test_ids = extract_features_and_metadata(split.test)

    assert set(train_legit_ids).issubset(set(train_all_ids))
    assert set(train_all_ids).isdisjoint(set(val_ids))
    assert set(train_all_ids).isdisjoint(set(test_ids))
    assert set(val_ids).isdisjoint(set(test_ids))

    # Fit Isolation Forest strictly on legitimate training rows only.
    iso_pipeline = build_isolation_forest_pipeline(
        n_estimators=n_estimators,
        max_samples=max_samples,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    start_fit = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        iso_pipeline.fit(x_train_legit)
    fit_duration = round(float(time.perf_counter() - start_fit), 4)
    fit_warning_messages = [f"{w.category.__name__}: {w.message}" for w in caught_warnings]

    # Fit anomaly normalizer and feature reference stats strictly on train_legitimate.
    raw_train_legit = score_raw_anomaly(iso_pipeline, x_train_legit)
    normalizer = fit_anomaly_normalizer(
        raw_train_legit,
        low_percentile=low_percentile,
        high_percentile=high_percentile,
    )
    feature_stats = fit_feature_reference_stats(x_train_legit)

    # Score raw anomaly and normalize for train, validation, and test splits.
    raw_train_all = score_raw_anomaly(iso_pipeline, x_train_all)
    raw_val = score_raw_anomaly(iso_pipeline, x_val)
    raw_test = score_raw_anomaly(iso_pipeline, x_test)

    norm_train_all = normalize_anomaly_scores(raw_train_all, normalizer)
    norm_val = normalize_anomaly_scores(raw_val, normalizer)
    norm_test = normalize_anomaly_scores(raw_test, normalizer)

    # Generate preserved Day 3 RF scores read-only (never retrained or re-tuned).
    rf_train_scores = predict_with_artifact(supervised_artifact, split.train)[
        "raw_score"
    ].to_numpy()
    rf_val_scores = predict_with_artifact(supervised_artifact, split.validation)[
        "raw_score"
    ].to_numpy()
    rf_test_scores = predict_with_artifact(supervised_artifact, split.test)["raw_score"].to_numpy()

    effective_weights = RiskWeights() if weights is None else weights
    effective_bands = RiskBandConfig() if bands is None else bands

    # Score val/test with full explainability; skip per-row reason codes on train for speed.
    scored_val = score_transactions_with_risk_engine(
        x_val,
        val_ids,
        rf_val_scores,
        raw_val,
        normalizer=normalizer,
        feature_stats=feature_stats,
        rf_threshold=rf_threshold,
        weights=effective_weights,
        bands=effective_bands,
        include_reason_codes=True,
    )
    scored_test = score_transactions_with_risk_engine(
        x_test,
        test_ids,
        rf_test_scores,
        raw_test,
        normalizer=normalizer,
        feature_stats=feature_stats,
        rf_threshold=rf_threshold,
        weights=effective_weights,
        bands=effective_bands,
        include_reason_codes=True,
    )

    val_anomaly_summary = _summarize_anomaly_split(y_val, raw_val, norm_val)
    test_anomaly_summary = _summarize_anomaly_split(y_test, raw_test, norm_test)
    train_anomaly_summary = _summarize_anomaly_split(y_train_all, raw_train_all, norm_train_all)

    val_risk_summary = _summarize_risk_band_metrics(y_val, scored_val, effective_bands)
    test_risk_summary = _summarize_risk_band_metrics(y_test, scored_test, effective_bands)

    # Verify Day 3 artifact remained untouched byte-for-byte.
    sup_sha_after = _file_sha256(sup_artifact_file)
    if sup_sha_after != sup_sha_before:
        raise RuntimeError("Day 3 supervised artifact changed unexpectedly during Day 4 run.")

    trained_at_utc = datetime.now(tz=UTC).isoformat()
    env_info = _build_environment_info()
    split_metadata = {
        "strategy": split_summary["strategy"],
        "group_boundary_timestamps": split.boundaries.group_boundary_timestamps,
        "train_rows": split.boundaries.train_rows,
        "validation_rows": split.boundaries.validation_rows,
        "test_rows": split.boundaries.test_rows,
        "train_fraud_count": split.boundaries.train_fraud_count,
        "validation_fraud_count": split.boundaries.validation_fraud_count,
        "test_fraud_count": split.boundaries.test_fraud_count,
        "train_time_range_seconds": list(split.boundaries.train_time_range),
        "validation_time_range_seconds": list(split.boundaries.validation_time_range),
        "test_time_range_seconds": list(split.boundaries.test_time_range),
        "train_row_id_sha256": split.boundaries.train_row_id_sha256,
        "validation_row_id_sha256": split.boundaries.validation_row_id_sha256,
        "test_row_id_sha256": split.boundaries.test_row_id_sha256,
        "verification_all_passed": verification["all_checks_passed"],
    }

    artifact_metadata: dict[str, Any] = {
        "risk_engine_version": RISK_ENGINE_VERSION,
        "anomaly_model_version": ANOMALY_MODEL_VERSION,
        "feature_names": list(ULB_FEATURE_COLUMNS),
        "feature_order": list(ULB_FEATURE_COLUMNS),
        "target_column": ULB_TARGET_COLUMN,
        "metadata_columns": [ORIGINAL_ROW_ID_COLUMN],
        "training_population": REFERENCE_POPULATION_TRAIN_LEGIT,
        "training_population_counts": legit_stats,
        "model_config": describe_pipeline_config(iso_pipeline),
        "raw_anomaly_score_definition": (
            "-IsolationForest.score_samples(X) (higher = more anomalous)"
        ),
        "anomaly_score_type": ANOMALY_SCORE_TYPE,
        "supervised_score_type": SUPERVISED_RESCALED_SCORE_TYPE,
        "composite_score_type": COMPOSITE_SCORE_TYPE,
        "is_calibrated_probability": False,
        "preserved_day3_artifact": {
            "filename": sup_artifact_file.name,
            "sha256": sup_sha_after,
            "model_version": supervised_artifact["metadata"]["model_version"],
            "model_key": supervised_artifact["metadata"]["model_key"],
            "selected_threshold": rf_threshold,
        },
        "normalizer": normalizer.to_dict(),
        "supervised_reference_distribution_train_all": compute_distribution_summary(
            rf_train_scores * 100.0
        ),
        "supervised_reference_distribution_train_legitimate": compute_distribution_summary(
            rf_train_scores[y_train_all == 0] * 100.0
        ),
        "feature_reference_stats": feature_stats.to_dict(),
        "risk_weights": effective_weights.to_dict(),
        "risk_bands": effective_bands.to_dict(),
        "fit_duration_seconds": fit_duration,
        "fit_warning_count": len(fit_warning_messages),
        "fit_warning_messages": fit_warning_messages,
        "dataset_provenance": provenance.to_dict(),
        "split_metadata": split_metadata,
        "trained_at_utc": trained_at_utc,
        "environment": env_info,
    }

    models_path = Path(models_dir)
    artifact_path = models_path / "risk_engine_v1.0.0_isolation_forest.joblib"
    manifest_path = models_path / "risk_engine_v1.0.0_manifest.json"
    save_risk_artifact(iso_pipeline, artifact_metadata, artifact_path, manifest_path=manifest_path)

    reports_path = Path(reports_dir)
    anomaly_report_path = reports_path / "day4_anomaly_summary.json"
    risk_report_path = reports_path / "day4_risk_engine_summary.json"

    anomaly_report: dict[str, Any] = {
        "generated_at_utc": trained_at_utc,
        "anomaly_model_version": ANOMALY_MODEL_VERSION,
        "training_population": REFERENCE_POPULATION_TRAIN_LEGIT,
        "training_population_counts": legit_stats,
        "model_config": describe_pipeline_config(iso_pipeline),
        "fit_duration_seconds": fit_duration,
        "fit_warning_count": len(fit_warning_messages),
        "fit_warning_messages": fit_warning_messages,
        "normalizer": normalizer.to_dict(),
        "is_calibrated_probability": False,
        "score_type": ANOMALY_SCORE_TYPE,
        "leakage_checks": {
            "fraud_rows_excluded_from_fit": True,
            "class_excluded_from_features": True,
            "original_row_id_excluded_from_features": True,
            "normalizer_fit_on_train_legitimate_only": True,
            "feature_stats_fit_on_train_legitimate_only": True,
            "validation_used_for_fit_or_normalization": False,
            "test_used_for_fit_or_normalization": False,
        },
        "dataset_provenance": provenance.to_dict(),
        "split_metadata": split_metadata,
        "splits": {
            "train_all": train_anomaly_summary,
            "validation": val_anomaly_summary,
            "test_read_only": test_anomaly_summary,
        },
        "terminology_note": (
            "Isolation Forest anomaly scores are NOT fraud probabilities. Normalized 0–100 "
            "values represent relative distance to the legitimate training reference distribution."
        ),
    }

    risk_report: dict[str, Any] = {
        "generated_at_utc": trained_at_utc,
        "risk_engine_version": RISK_ENGINE_VERSION,
        "anomaly_model_version": ANOMALY_MODEL_VERSION,
        "preserved_day3_artifact": artifact_metadata["preserved_day3_artifact"],
        "is_calibrated_probability": False,
        "supervised_score_type": SUPERVISED_RESCALED_SCORE_TYPE,
        "anomaly_score_type": ANOMALY_SCORE_TYPE,
        "composite_score_type": COMPOSITE_SCORE_TYPE,
        "risk_weights": effective_weights.to_dict(),
        "risk_bands": effective_bands.to_dict(),
        "normalization_methodology": {
            "supervised_rf": (
                "Linear rescaling from [0, 1] uncalibrated Day 3 RF score to [0, 100] "
                "(supervised_score = clip(raw_rf_score * 100, 0, 100))."
            ),
            "isolation_forest": (
                f"Percentile min-max scaling of -score_samples(X) using p{low_percentile:g} "
                f"to p{high_percentile:g} of legitimate training transactions only, clipped to "
                "[0, 100]."
            ),
            "anomaly_normalizer": normalizer.to_dict(),
            "supervised_reference_distribution_train_legitimate": artifact_metadata[
                "supervised_reference_distribution_train_legitimate"
            ],
        },
        "leakage_checks": {
            "day3_artifact_unchanged": True,
            "fraud_rows_excluded_from_iso_fit": True,
            "normalizer_fit_on_train_legitimate_only": True,
            "feature_stats_fit_on_train_legitimate_only": True,
            "test_used_for_tuning_or_selection": False,
            "train_val_row_id_disjoint": True,
            "train_test_row_id_disjoint": True,
            "val_test_row_id_disjoint": True,
        },
        "dataset_provenance": provenance.to_dict(),
        "split_metadata": split_metadata,
        "band_distribution": {
            "validation": val_risk_summary["band_counts"],
            "test": test_risk_summary["band_counts"],
        },
        "validation_evaluation": val_risk_summary,
        "test_evaluation_read_only": test_risk_summary,
        "terminology_note": (
            "The combined risk_score is a POC triage index (0–100), NOT a calibrated fraud "
            "probability. The 0.70 / 0.30 weighting is a POC assumption. All outputs are "
            "human-review investigation recommendations only."
        ),
    }

    _write_json(anomaly_report_path, anomaly_report)
    _write_json(risk_report_path, risk_report)

    return Day4PipelineResult(
        artifact_path=artifact_path,
        manifest_path=manifest_path,
        anomaly_report_path=anomaly_report_path,
        risk_engine_report_path=risk_report_path,
        validation_summary=val_risk_summary,
        test_summary=test_risk_summary,
    )
