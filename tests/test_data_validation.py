"""Unit tests for ULB dataset loading, validation, and chronological splitting.

All test fixtures in this module are tiny synthetic in-memory DataFrames created
solely to verify schema validation, data-quality checks, and leakage guards.
They are NOT real transactions or model-evaluation evidence.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from creditguard.data import (
    ULB_PCA_COLUMNS,
    ULB_REQUIRED_COLUMNS,
    DatasetNotFoundError,
    DatasetValidationError,
    load_ulb_dataset,
    split_chronologically,
    validate_ulb_dataframe,
)


def _make_synthetic_ulb_df(rows: int = 20, *, sorted_time: bool = True) -> pd.DataFrame:
    """Build a small deterministic synthetic ULB-shaped DataFrame for unit tests."""
    rng = np.random.default_rng(42)
    times = np.arange(rows, dtype=float) * 10.0
    if not sorted_time:
        times = times[::-1]

    data: dict[str, np.ndarray] = {"Time": times}
    for col in ULB_PCA_COLUMNS:
        data[col] = rng.normal(0.0, 1.0, size=rows)
    data["Amount"] = np.round(rng.uniform(1.0, 250.0, size=rows), 2)
    classes = np.zeros(rows, dtype=int)
    if rows >= 10:
        classes[3] = 1
        classes[-2] = 1
    data["Class"] = classes
    return pd.DataFrame(data, columns=list(ULB_REQUIRED_COLUMNS))


def test_missing_dataset_raises_clear_error(tmp_path: Path) -> None:
    missing_path = tmp_path / "creditcard.csv"
    with pytest.raises(DatasetNotFoundError, match="data/raw/creditcard.csv"):
        load_ulb_dataset(missing_path)


def test_load_and_validate_valid_synthetic_csv(tmp_path: Path) -> None:
    csv_path = tmp_path / "synthetic_ulb_fixture.csv"
    fixture_df = _make_synthetic_ulb_df(20)
    fixture_df.to_csv(csv_path, index=False)

    loaded, report = load_ulb_dataset(csv_path)
    assert len(loaded) == 20
    assert report.row_count == 20
    assert report.column_count == 31
    assert report.missing_values_total == 0
    assert report.infinite_values_total == 0
    assert report.duplicate_row_count == 0
    assert report.fraud_count == 2
    assert report.legitimate_count == 18
    assert report.fraud_prevalence == pytest.approx(0.10)
    assert report.is_time_sorted is True


def test_rejects_missing_required_columns() -> None:
    df = _make_synthetic_ulb_df(10).drop(columns=["V28", "Amount"])
    with pytest.raises(DatasetValidationError, match="Missing required ULB column"):
        validate_ulb_dataframe(df)


@pytest.mark.parametrize("bad_col", ["PAN", "cvv", "pin", "card_number"])
def test_rejects_prohibited_sensitive_columns(bad_col: str) -> None:
    df = _make_synthetic_ulb_df(10)
    df[bad_col] = "synthetic"
    with pytest.raises(DatasetValidationError, match="Prohibited sensitive column"):
        validate_ulb_dataframe(df)


def test_rejects_nulls_and_invalid_class_in_strict_mode() -> None:
    df = _make_synthetic_ulb_df(10)
    df.loc[0, "V1"] = np.nan
    df.loc[1, "Class"] = 2

    with pytest.raises(DatasetValidationError) as exc_info:
        validate_ulb_dataframe(df, strict_quality=True)

    joined = " ".join(exc_info.value.issues)
    assert "missing value" in joined
    assert "invalid Class" in joined


def test_rejects_negative_amount_and_infinite_values() -> None:
    df = _make_synthetic_ulb_df(10)
    df.loc[0, "Amount"] = -5.0
    df.loc[2, "V3"] = np.inf

    with pytest.raises(DatasetValidationError) as exc_info:
        validate_ulb_dataframe(df, strict_quality=True)

    joined = " ".join(exc_info.value.issues)
    assert "negative Amount" in joined
    assert "infinite value" in joined


def test_reports_duplicates_and_unsorted_time_as_warnings() -> None:
    df = _make_synthetic_ulb_df(10, sorted_time=False)
    df_with_dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)

    report = validate_ulb_dataframe(df_with_dup, strict_quality=True)
    assert report.duplicate_row_count == 1
    assert report.is_time_sorted is False
    assert any("duplicate" in warning.lower() for warning in report.warnings)
    assert any("not monotonically sorted" in warning.lower() for warning in report.warnings)


def test_chronological_split_is_ordered_disjoint_and_lossless() -> None:
    df = _make_synthetic_ulb_df(100, sorted_time=False)
    split = split_chronologically(df, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15)

    assert len(split.train) == 70
    assert len(split.validation) == 15
    assert len(split.test) == 15
    assert split.boundaries.total_rows == 100
    assert split.boundaries.test_start_index == 85
    assert split.boundaries.test_end_index == 100
    assert split.train["Time"].max() <= split.validation["Time"].min()
    assert split.validation["Time"].max() <= split.test["Time"].min()
    assert (
        split.boundaries.train_fraud_count
        + split.boundaries.validation_fraud_count
        + split.boundaries.test_fraud_count
        == int((df["Class"] == 1).sum())
    )


def test_chronological_split_validates_ratios() -> None:
    df = _make_synthetic_ulb_df(20)
    with pytest.raises(ValueError, match="sum to 1.0"):
        split_chronologically(df, train_ratio=0.5, val_ratio=0.2, test_ratio=0.2)
