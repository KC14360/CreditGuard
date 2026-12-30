"""Feature extraction, strict zero-leakage checks, and training-only deduplication."""

from typing import Any

import numpy as np
import pandas as pd

from creditguard.data.ulb_loader import (
    PROHIBITED_COLUMN_NAMES,
    ULB_FEATURE_COLUMNS,
    ULB_TARGET_COLUMN,
)

ORIGINAL_ROW_ID_COLUMN = "original_row_id"
_FORBIDDEN_FEATURE_COLUMNS: frozenset[str] = frozenset({ULB_TARGET_COLUMN, ORIGINAL_ROW_ID_COLUMN})


def validate_no_prohibited_columns(df: pd.DataFrame) -> None:
    """Reject DataFrames containing prohibited sensitive payment or PII column names."""
    lower_to_original = {str(col).strip().lower(): str(col) for col in df.columns}
    prohibited_found = sorted(
        lower_to_original[name] for name in PROHIBITED_COLUMN_NAMES if name in lower_to_original
    )
    if prohibited_found:
        raise ValueError(
            "Prohibited sensitive column(s) detected: " + ", ".join(prohibited_found)
        )


def validate_feature_matrix(
    df: pd.DataFrame,
    *,
    feature_columns: tuple[str, ...] = ULB_FEATURE_COLUMNS,
) -> pd.DataFrame:
    """Return a clean feature-only DataFrame ordered strictly by feature_columns."""
    validate_no_prohibited_columns(df)

    missing = [col for col in feature_columns if col not in df.columns]
    if missing:
        raise ValueError("Missing required feature column(s): " + ", ".join(missing))

    forbidden_in_features = [col for col in feature_columns if col in _FORBIDDEN_FEATURE_COLUMNS]
    if forbidden_in_features:
        raise ValueError(
            "Forbidden non-feature column(s) requested in feature matrix: "
            + ", ".join(forbidden_in_features)
        )

    x_df = df.loc[:, list(feature_columns)].copy()

    bool_cols = [col for col in feature_columns if pd.api.types.is_bool_dtype(x_df[col])]
    if bool_cols:
        raise ValueError("Feature column(s) must be numeric, not boolean: " + ", ".join(bool_cols))

    non_numeric = [col for col in feature_columns if not pd.api.types.is_numeric_dtype(x_df[col])]
    if non_numeric:
        raise ValueError("Feature column(s) must be numeric: " + ", ".join(non_numeric))

    values = x_df.to_numpy(dtype=np.float64, copy=False)
    if not np.isfinite(values).all():
        raise ValueError("Feature matrix contains NaN or infinite values.")

    if ULB_TARGET_COLUMN in x_df.columns or ORIGINAL_ROW_ID_COLUMN in x_df.columns:
        raise AssertionError("Target or original_row_id leaked into feature matrix.")

    return x_df


def extract_features_and_metadata(
    df: pd.DataFrame,
    *,
    feature_columns: tuple[str, ...] = ULB_FEATURE_COLUMNS,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Extract (X, y, original_row_id) while enforcing strict leakage boundaries.

    Guarantees:
    - original_row_id is extracted from df.index and never enters X.
    - Class is extracted as y and never enters X.
    - Returned X contains only feature_columns in exact canonical order.
    """
    if not df.index.is_unique:
        raise ValueError("DataFrame index must be unique to preserve original_row_id.")

    if ULB_TARGET_COLUMN not in df.columns:
        raise ValueError(f"Missing target column '{ULB_TARGET_COLUMN}'.")

    x_df = validate_feature_matrix(df, feature_columns=feature_columns)

    y_raw = df[ULB_TARGET_COLUMN]
    if pd.api.types.is_bool_dtype(y_raw) or not pd.api.types.is_numeric_dtype(y_raw):
        raise ValueError(f"Target column '{ULB_TARGET_COLUMN}' must be numeric integer {{0, 1}}.")
    y_float = y_raw.to_numpy(dtype=np.float64, copy=False)
    if not np.isfinite(y_float).all() or not np.isin(y_float, [0.0, 1.0]).all():
        raise ValueError(f"Target column '{ULB_TARGET_COLUMN}' must contain strictly {{0, 1}}.")
    y_arr = y_float.astype(np.int64)

    row_ids = df.index.to_numpy(dtype=np.int64, copy=True)

    assert len(x_df) == len(y_arr) == len(row_ids)
    assert list(x_df.columns) == list(feature_columns)
    assert ULB_TARGET_COLUMN not in x_df.columns
    assert ORIGINAL_ROW_ID_COLUMN not in x_df.columns

    return x_df, y_arr, row_ids


def deduplicate_training_split(
    train_df: pd.DataFrame,
    *,
    feature_columns: tuple[str, ...] = ULB_FEATURE_COLUMNS,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Create a deduplicated copy of train_df using feature columns only.

    Never uses Class to decide which duplicate record to retain (keep='first'
    on feature_columns order only) and reports conflicting-label groups separately.
    """
    if not train_df.index.is_unique:
        raise ValueError("Training DataFrame index must be unique before deduplication.")

    dup_all_mask = train_df.duplicated(subset=list(feature_columns), keep=False)
    conflicting_group_count = 0
    conflicting_row_count = 0
    conflicting_row_ids: list[int] = []

    if bool(dup_all_mask.any()):
        dup_subset = train_df.loc[dup_all_mask]
        grouped = dup_subset.groupby(list(feature_columns), sort=False, dropna=False)
        label_counts = grouped[ULB_TARGET_COLUMN].nunique(dropna=False)
        conflicting_group_count = int((label_counts > 1).sum())
        if conflicting_group_count > 0:
            conflict_mask = grouped[ULB_TARGET_COLUMN].transform("nunique") > 1
            conflict_rows = dup_subset.loc[conflict_mask]
            conflicting_row_count = int(len(conflict_rows))
            conflicting_row_ids = [int(i) for i in conflict_rows.index.tolist()]

    # Deduplicate strictly on feature columns — Class is never inspected for retention.
    removed_mask = train_df.duplicated(subset=list(feature_columns), keep="first")
    removed_df = train_df.loc[removed_mask]
    dedup_df = train_df.loc[~removed_mask].copy()

    summary: dict[str, Any] = {
        "keep_strategy": "first_on_feature_columns_only",
        "used_class_for_retention": False,
        "feature_columns_checked": list(feature_columns),
        "original_row_count": int(len(train_df)),
        "deduplicated_row_count": int(len(dedup_df)),
        "removed_duplicate_row_count": int(len(removed_df)),
        "removed_fraud_row_count": int((removed_df[ULB_TARGET_COLUMN] == 1).sum()),
        "removed_legitimate_row_count": int((removed_df[ULB_TARGET_COLUMN] == 0).sum()),
        "original_fraud_count": int((train_df[ULB_TARGET_COLUMN] == 1).sum()),
        "deduplicated_fraud_count": int((dedup_df[ULB_TARGET_COLUMN] == 1).sum()),
        "total_rows_in_feature_duplicate_groups": int(dup_all_mask.sum()),
        "conflicting_label_group_count": conflicting_group_count,
        "conflicting_label_row_count": conflicting_row_count,
        "conflicting_label_original_row_ids": conflicting_row_ids,
    }
    return dedup_df, summary
