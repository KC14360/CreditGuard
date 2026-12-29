"""Read-only exploratory data analysis (EDA) summary generator for ULB data."""

from typing import Any

import numpy as np
import pandas as pd

from creditguard.data.ulb_loader import (
    ULB_FEATURE_COLUMNS,
    ULB_PCA_COLUMNS,
    ULB_REQUIRED_COLUMNS,
    ULB_TARGET_COLUMN,
)

AMOUNT_QUANTILES: tuple[float, ...] = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.999)
AMOUNT_BANDS: tuple[tuple[str, float | None, float | None], ...] = (
    ("0", 0.0, 0.0),
    ("(0, 10]", 0.0, 10.0),
    ("(10, 50]", 10.0, 50.0),
    ("(50, 100]", 50.0, 100.0),
    ("(100, 500]", 100.0, 500.0),
    ("(500, 1000]", 500.0, 1000.0),
    ("> 1000", 1000.0, None),
)


def _safe_float(value: Any, *, digits: int = 8) -> float | None:
    """Convert numeric values into JSON-safe rounded floats (NaN/inf -> None)."""
    if value is None:
        return None
    val = float(value)
    if not np.isfinite(val):
        return None
    return round(val, digits)


def _summarize_distribution(series: pd.Series) -> dict[str, Any]:
    """Compute descriptive statistics and quantiles for a numeric series."""
    quantiles = series.quantile(list(AMOUNT_QUANTILES))
    q25 = float(quantiles[0.25])
    q75 = float(quantiles[0.75])
    return {
        "count": int(series.count()),
        "min": _safe_float(series.min()),
        "max": _safe_float(series.max()),
        "mean": _safe_float(series.mean()),
        "std": _safe_float(series.std(ddof=1)),
        "median": _safe_float(quantiles[0.50]),
        "iqr": _safe_float(q75 - q25),
        "skewness": _safe_float(series.skew()),
        "percentiles": {
            f"p{str(q * 100).rstrip('0').rstrip('.')}": _safe_float(quantiles[q])
            for q in AMOUNT_QUANTILES
        },
    }


def _amount_threshold_bands(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Count total transactions and fraud labels across descriptive Amount bands."""
    amount = frame["Amount"]
    label = frame[ULB_TARGET_COLUMN]
    total_rows = len(frame)
    bands: list[dict[str, Any]] = []
    for band_label, low, high in AMOUNT_BANDS:
        if low == 0.0 and high == 0.0:
            mask = amount == 0.0
        elif high is None:
            mask = amount > float(low)
        else:
            mask = (amount > float(low)) & (amount <= high)
        count = int(mask.sum())
        fraud_count = int((label[mask] == 1).sum())
        bands.append(
            {
                "band": band_label,
                "count": count,
                "share_pct": _safe_float((count / total_rows) * 100.0, digits=4),
                "fraud_count": fraud_count,
                "fraud_rate_pct": _safe_float(
                    (fraud_count / count) * 100.0 if count > 0 else 0.0,
                    digits=4,
                ),
            }
        )
    return bands


def _build_amount_distribution(frame: pd.DataFrame) -> dict[str, Any]:
    """Summarize transaction Amount overall, by class, zero values, and bands."""
    class_0 = frame.loc[frame[ULB_TARGET_COLUMN] == 0, "Amount"]
    class_1 = frame.loc[frame[ULB_TARGET_COLUMN] == 1, "Amount"]
    zero_mask = frame["Amount"] == 0.0
    zero_count = int(zero_mask.sum())
    zero_fraud = int((frame.loc[zero_mask, ULB_TARGET_COLUMN] == 1).sum())
    total_rows = len(frame)
    return {
        "overall": _summarize_distribution(frame["Amount"]),
        "by_class": {
            "0": _summarize_distribution(class_0),
            "1": _summarize_distribution(class_1),
        },
        "zero_amount_count": zero_count,
        "zero_amount_pct": _safe_float((zero_count / total_rows) * 100.0, digits=6),
        "zero_amount_fraud_count": zero_fraud,
        "zero_amount_fraud_rate_pct": _safe_float(
            (zero_fraud / zero_count) * 100.0 if zero_count > 0 else 0.0,
            digits=4,
        ),
        "threshold_bands": _amount_threshold_bands(frame),
    }


def _build_time_bins(frame: pd.DataFrame, *, bin_hours: int) -> list[dict[str, Any]]:
    """Aggregate elapsed Time into fixed-width hour bins (no calendar assumptions)."""
    time_hours = frame["Time"] / 3600.0
    max_hour = float(time_hours.max())
    upper = int(np.ceil(max_hour / bin_hours) * bin_hours)
    upper = max(upper, bin_hours)
    edges = list(range(0, upper + bin_hours, bin_hours))

    binned = pd.cut(time_hours, bins=edges, right=False, include_lowest=True)
    # Include exact upper edge in the final bin if max_hour lands on an edge.
    binned = binned.fillna(binned.cat.categories[-1])

    grouped = frame.groupby(binned, observed=False)[ULB_TARGET_COLUMN].agg(["count", "sum"])
    bins_out: list[dict[str, Any]] = []
    for interval, row in grouped.iterrows():
        count = int(row["count"])
        fraud = int(row["sum"])
        bins_out.append(
            {
                "start_hour": int(interval.left),
                "end_hour": int(interval.right),
                "label": f"[{int(interval.left)}, {int(interval.right)})h",
                "transaction_count": count,
                "fraud_count": fraud,
                "fraud_rate_pct": _safe_float(
                    (fraud / count) * 100.0 if count > 0 else 0.0,
                    digits=4,
                ),
            }
        )
    return bins_out


def _build_time_distribution(frame: pd.DataFrame) -> dict[str, Any]:
    """Summarize elapsed Time range, ordering, timestamp density, and hour bins."""
    time_col = frame["Time"]
    time_min = float(time_col.min())
    time_max = float(time_col.max())
    time_diffs = time_col.diff()
    value_counts = time_col.value_counts()
    return {
        "min_seconds": _safe_float(time_min),
        "max_seconds": _safe_float(time_max),
        "duration_seconds": _safe_float(time_max - time_min),
        "duration_hours": _safe_float((time_max - time_min) / 3600.0, digits=4),
        "is_monotonic_increasing": bool(time_col.is_monotonic_increasing),
        "out_of_order_transitions": int((time_diffs < 0).sum()),
        "unique_timestamps": int(time_col.nunique()),
        "max_transactions_per_timestamp": int(value_counts.max()),
        "bins": _build_time_bins(frame, bin_hours=6),
        "hourly_bins": _build_time_bins(frame, bin_hours=1),
    }


def _build_feature_summaries(frame: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Summarize every feature column overall and conditional on Class."""
    class_0_df = frame.loc[frame[ULB_TARGET_COLUMN] == 0]
    class_1_df = frame.loc[frame[ULB_TARGET_COLUMN] == 1]

    summaries: dict[str, dict[str, Any]] = {}
    for col in ULB_FEATURE_COLUMNS:
        series = frame[col]
        c0 = class_0_df[col]
        c1 = class_1_df[col]
        mean_0 = float(c0.mean())
        mean_1 = float(c1.mean())
        std_0 = float(c0.std(ddof=1)) if len(c0) > 1 else 0.0
        std_1 = float(c1.std(ddof=1)) if len(c1) > 1 else 0.0
        pooled_std = float(np.sqrt((std_0**2 + std_1**2) / 2.0))
        smd = (mean_1 - mean_0) / pooled_std if pooled_std > 0.0 else None

        q01, q25, q50, q75, q99 = series.quantile([0.01, 0.25, 0.50, 0.75, 0.99]).tolist()
        summaries[col] = {
            "dtype": str(series.dtype),
            "non_null_count": int(series.count()),
            "min": _safe_float(series.min()),
            "max": _safe_float(series.max()),
            "mean": _safe_float(series.mean()),
            "std": _safe_float(series.std(ddof=1)),
            "median": _safe_float(q50),
            "p1": _safe_float(q01),
            "q25": _safe_float(q25),
            "q75": _safe_float(q75),
            "iqr": _safe_float(q75 - q25),
            "p99": _safe_float(q99),
            "skewness": _safe_float(series.skew()),
            "class_0_mean": _safe_float(mean_0),
            "class_0_std": _safe_float(std_0),
            "class_0_median": _safe_float(c0.median()),
            "class_1_mean": _safe_float(mean_1),
            "class_1_std": _safe_float(std_1),
            "class_1_median": _safe_float(c1.median()),
            "standardized_mean_diff": _safe_float(smd, digits=6),
        }
    return summaries


def _build_correlations(frame: pd.DataFrame) -> dict[str, Any]:
    """Compute descriptive Pearson correlations with Class and top feature pairs."""
    corr_matrix = frame.loc[:, list(ULB_REQUIRED_COLUMNS)].corr(method="pearson")
    class_corr = corr_matrix[ULB_TARGET_COLUMN].drop(labels=[ULB_TARGET_COLUMN])
    class_corr_sorted = sorted(
        (
            {"feature": str(feat), "pearson_r": _safe_float(val, digits=6)}
            for feat, val in class_corr.items()
        ),
        key=lambda item: abs(item["pearson_r"] or 0.0),
        reverse=True,
    )

    positives = sorted(
        (item for item in class_corr_sorted if (item["pearson_r"] or 0.0) > 0),
        key=lambda item: item["pearson_r"] or 0.0,
        reverse=True,
    )[:5]
    negatives = sorted(
        (item for item in class_corr_sorted if (item["pearson_r"] or 0.0) < 0),
        key=lambda item: item["pearson_r"] or 0.0,
    )[:5]

    feature_corr = corr_matrix.loc[list(ULB_FEATURE_COLUMNS), list(ULB_FEATURE_COLUMNS)]
    pairs: list[dict[str, Any]] = []
    cols = list(ULB_FEATURE_COLUMNS)
    for i, col_a in enumerate(cols):
        for col_b in cols[i + 1 :]:
            val = feature_corr.loc[col_a, col_b]
            if np.isfinite(val):
                pairs.append(
                    {
                        "feature_a": col_a,
                        "feature_b": col_b,
                        "pearson_r": _safe_float(val, digits=6),
                    }
                )
    top_pairs = sorted(pairs, key=lambda item: abs(item["pearson_r"] or 0.0), reverse=True)[:10]

    return {
        "pearson_with_class_ranked_by_abs": class_corr_sorted,
        "top_positive_with_class": positives,
        "top_negative_with_class": negatives,
        "top_feature_pairs_by_abs_corr": top_pairs,
        "note": (
            "Descriptive full-dataset correlations computed for EDA only. "
            "No model fitting, feature selection, or threshold tuning is performed here."
        ),
    }


def generate_eda_summary(
    df: pd.DataFrame,
    *,
    dataset_label: str = "ULB Credit Card Fraud Detection (creditcard.csv)",
) -> dict[str, Any]:
    """Generate a deterministic, JSON-serializable EDA summary without mutating df."""
    subset = df.loc[:, list(ULB_REQUIRED_COLUMNS)]
    total_records = len(subset)
    fraud_count = int((subset[ULB_TARGET_COLUMN] == 1).sum())
    legit_count = int((subset[ULB_TARGET_COLUMN] == 0).sum())
    fraud_pct = (fraud_count / total_records) * 100.0 if total_records > 0 else 0.0
    legit_pct = (legit_count / total_records) * 100.0 if total_records > 0 else 0.0
    imbalance_ratio = (legit_count / fraud_count) if fraud_count > 0 else None
    one_in_n = (total_records / fraud_count) if fraud_count > 0 else None

    time_span_seconds = float(subset["Time"].max() - subset["Time"].min())
    return {
        "dataset_label": dataset_label,
        "overview": {
            "total_records": total_records,
            "total_columns": int(len(df.columns)),
            "required_columns": len(ULB_REQUIRED_COLUMNS),
            "feature_count": len(ULB_FEATURE_COLUMNS),
            "pca_feature_count": len(ULB_PCA_COLUMNS),
            "target_column": ULB_TARGET_COLUMN,
            "elapsed_time_span_seconds": _safe_float(time_span_seconds),
            "elapsed_time_span_hours": _safe_float(time_span_seconds / 3600.0, digits=4),
        },
        "class_distribution": {
            "legitimate_count": legit_count,
            "fraud_count": fraud_count,
            "legitimate_pct": _safe_float(legit_pct, digits=6),
            "fraud_pct": _safe_float(fraud_pct, digits=6),
            "imbalance_ratio_legit_to_fraud": _safe_float(imbalance_ratio, digits=4),
            "one_in_n_transactions_is_fraud": _safe_float(one_in_n, digits=4),
        },
        "amount_distribution": _build_amount_distribution(subset),
        "time_distribution": _build_time_distribution(subset),
        "feature_summaries": _build_feature_summaries(subset),
        "correlations": _build_correlations(subset),
        "methodology_notes": [
            "V1-V28 are anonymized PCA components; real-world meanings are unavailable.",
            (
                "Time represents seconds elapsed since the first transaction, "
                "not a calendar timestamp."
            ),
            "Amount is reported as benchmark transaction value without assumed currency.",
            (
                "No ML model training, scaling, resampling, or threshold tuning "
                "was performed in Day 2."
            ),
        ],
    }
