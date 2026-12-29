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
    analyze_cross_partition_duplicates,
    analyze_timestamp_boundaries,
    build_split_summary,
    compute_file_provenance,
    generate_eda_summary,
    load_ulb_dataset,
    run_day2_pipeline,
    split_chronologically,
    validate_ulb_dataframe,
    verify_chronological_split,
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


def test_empty_csv_and_directory_path_raise_errors(tmp_path: Path) -> None:
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="empty"):
        load_ulb_dataset(empty_csv)

    with pytest.raises(DatasetNotFoundError, match="not a regular file"):
        load_ulb_dataset(tmp_path)


def test_rejects_boolean_and_fractional_class_labels_and_non_numeric_columns() -> None:
    bool_df = _make_synthetic_ulb_df(10)
    bool_df["Class"] = bool_df["Class"].astype(bool)
    with pytest.raises(DatasetValidationError, match="boolean|invalid Class"):
        validate_ulb_dataframe(bool_df)

    float_label_df = _make_synthetic_ulb_df(10)
    float_label_df["Class"] = float_label_df["Class"].astype(float)
    float_label_df.loc[2, "Class"] = 0.5
    with pytest.raises(DatasetValidationError, match="invalid Class"):
        validate_ulb_dataframe(float_label_df)

    str_df = _make_synthetic_ulb_df(10)
    str_df["Amount"] = str_df["Amount"].astype(str)
    with pytest.raises(DatasetValidationError, match="Non-numeric"):
        validate_ulb_dataframe(str_df)


def test_rejects_negative_time_and_warns_on_extra_columns() -> None:
    df = _make_synthetic_ulb_df(10)
    df.loc[0, "Time"] = -1.0
    with pytest.raises(DatasetValidationError, match="negative Time"):
        validate_ulb_dataframe(df, strict_quality=True)

    extra_df = _make_synthetic_ulb_df(10)
    extra_df["unexpected_note"] = "meta"
    report = validate_ulb_dataframe(extra_df, strict_quality=True)
    assert report.unexpected_columns == ("unexpected_note",)
    assert any("unexpected_note" in w for w in report.warnings)


def test_reports_duplicate_groups_and_conflicting_labels() -> None:
    df = _make_synthetic_ulb_df(10)
    exact_dup = df.iloc[[0]].copy()
    conflict_dup = df.iloc[[1]].copy()
    conflict_dup["Class"] = 1 - int(conflict_dup["Class"].iloc[0])
    combined = pd.concat([df, exact_dup, conflict_dup], ignore_index=True)

    report = validate_ulb_dataframe(combined, strict_quality=True)
    assert report.duplicate_row_count == 1
    assert report.duplicate_rows_in_groups == 2
    assert report.feature_duplicate_row_count == 2
    assert report.conflicting_label_group_count == 1


def test_chronological_split_preserves_original_identity_and_has_no_overlap() -> None:
    df = _make_synthetic_ulb_df(100, sorted_time=False)
    df_before = df.copy(deep=True)

    split = split_chronologically(df, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15)
    pd.testing.assert_frame_equal(df, df_before)

    train_ids = set(split.train.index)
    val_ids = set(split.validation.index)
    test_ids = set(split.test.index)
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)
    assert train_ids | val_ids | test_ids == set(df.index)

    assert split.train["Time"].is_monotonic_increasing
    assert split.validation["Time"].is_monotonic_increasing
    assert split.test["Time"].is_monotonic_increasing
    assert split.train["Time"].max() <= split.validation["Time"].min()
    assert split.validation["Time"].max() <= split.test["Time"].min()

    # Confirm preserved indices still map back to identical source rows.
    pd.testing.assert_frame_equal(
        split.train,
        df.loc[split.train.index, list(ULB_REQUIRED_COLUMNS)],
    )

    verification = verify_chronological_split(split, df)
    assert verification["all_checks_passed"] is True
    assert verification["overlap_train_val"] == 0
    assert verification["overlap_train_test"] == 0
    assert verification["overlap_val_test"] == 0
    assert verification["original_row_identity_preserved"] is True


def test_chronological_split_rejects_duplicate_source_index() -> None:
    df = _make_synthetic_ulb_df(10)
    df.index = [0, 0, 2, 3, 4, 5, 6, 7, 8, 9]
    with pytest.raises(ValueError, match="unique"):
        split_chronologically(df)


def test_chronological_split_detects_time_boundary_ties_and_is_reproducible() -> None:
    df = _make_synthetic_ulb_df(20, sorted_time=True)
    # Place identical Time across the row-based train/val boundary (index 13 and 14 for 70% of 20).
    df.loc[14, "Time"] = df.loc[13, "Time"]

    # Default Alt A behavior groups tied boundary timestamps into the earlier partition.
    split_a = split_chronologically(df, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15)
    split_b = split_chronologically(df, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15)

    assert len(split_a.train) == 15
    assert len(split_a.validation) == 2
    assert len(split_a.test) == 3
    assert split_a.train["Time"].max() < split_a.validation["Time"].min()
    assert split_a.validation["Time"].max() < split_a.test["Time"].min()
    assert split_a.boundaries.boundary_tied_time_train_val is False
    assert split_a.boundaries.boundary_tied_time_val_test is False
    assert split_a.boundaries.group_boundary_timestamps is True
    assert split_a.boundaries == split_b.boundaries
    pd.testing.assert_frame_equal(split_a.train, split_b.train)
    pd.testing.assert_frame_equal(split_a.validation, split_b.validation)
    pd.testing.assert_frame_equal(split_a.test, split_b.test)

    summary_a = build_split_summary(split_a, df)
    summary_b = build_split_summary(split_b, df)
    assert summary_a == summary_b
    assert summary_a["verification"]["all_checks_passed"] is True
    assert summary_a["verification"]["strict_cross_train_val_ordered"] is True
    assert summary_a["verification"]["strict_cross_val_test_ordered"] is True

    # Opt-out row-based mode preserves boundary ties for diagnostic comparison.
    row_based = split_chronologically(
        df,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        group_boundary_timestamps=False,
    )
    assert row_based.boundaries.boundary_tied_time_train_val is True
    assert row_based.boundaries.boundary_tied_count_train_val >= 2
    assert row_based.boundaries.group_boundary_timestamps is False


def test_chronological_split_alt_a_moves_val_test_tie_to_validation() -> None:
    df = _make_synthetic_ulb_df(20, sorted_time=True)
    # Tie rows 15, 16, 17 at Time=160.0 across the row-based val/test boundary (17).
    df.loc[15, "Time"] = 160.0
    df.loc[16, "Time"] = 160.0
    df.loc[17, "Time"] = 160.0
    split = split_chronologically(df, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15)
    assert len(split.train) == 14
    assert len(split.validation) == 4
    assert len(split.test) == 2
    assert split.validation["Time"].max() == 160.0
    assert split.test["Time"].min() == 180.0
    assert split.validation["Time"].max() < split.test["Time"].min()
    verification = verify_chronological_split(split, df)
    assert verification["all_checks_passed"] is True
    assert verification["strict_cross_val_test_ordered"] is True


def test_chronological_split_raises_when_grouped_timestamps_collapse_partition() -> None:
    df = _make_synthetic_ulb_df(10, sorted_time=True)
    df["Time"] = 50.0
    with pytest.raises(ValueError, match="strict timestamp separation"):
        split_chronologically(df, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15)


def test_generate_eda_summary_and_provenance_are_accurate_and_reproducible(
    tmp_path: Path,
) -> None:
    df = _make_synthetic_ulb_df(40, sorted_time=False)
    df_before = df.copy(deep=True)
    eda_a = generate_eda_summary(df, dataset_label="synthetic_unit_test_fixture")
    eda_b = generate_eda_summary(df, dataset_label="synthetic_unit_test_fixture")

    pd.testing.assert_frame_equal(df, df_before)
    assert eda_a == eda_b
    assert eda_a["overview"]["total_records"] == 40
    assert eda_a["class_distribution"]["fraud_count"] == 2
    assert eda_a["class_distribution"]["legitimate_count"] == 38
    assert eda_a["class_distribution"]["imbalance_ratio_legit_to_fraud"] == pytest.approx(19.0)
    assert len(eda_a["feature_summaries"]) == 30
    assert "overall" in eda_a["amount_distribution"]
    assert "by_class" in eda_a["amount_distribution"]
    assert eda_a["time_distribution"]["is_monotonic_increasing"] is False
    assert len(eda_a["time_distribution"]["bins"]) > 0

    csv_path = tmp_path / "fixture.csv"
    df.to_csv(csv_path, index=False)
    prov = compute_file_provenance(csv_path, display_path="fixture.csv")
    assert prov.display_path == "fixture.csv"
    assert prov.size_bytes == csv_path.stat().st_size
    assert len(prov.sha256) == 64


def test_run_day2_pipeline_writes_all_reports_and_handles_missing_file(
    tmp_path: Path,
) -> None:
    missing = tmp_path / "missing.csv"
    reports_dir = tmp_path / "reports"
    with pytest.raises(DatasetNotFoundError):
        run_day2_pipeline(missing, reports_dir)
    assert not (reports_dir / "data_validation.json").exists()

    csv_path = tmp_path / "synthetic.csv"
    _make_synthetic_ulb_df(40, sorted_time=False).to_csv(csv_path, index=False)
    result = run_day2_pipeline(csv_path, reports_dir, display_path="synthetic.csv")

    assert result.validation_report_path == reports_dir / "data_validation.json"
    assert result.eda_report_path == reports_dir / "eda_summary.json"
    assert result.split_report_path == reports_dir / "split_summary.json"
    for report_path in (
        result.validation_report_path,
        result.eda_report_path,
        result.split_report_path,
    ):
        assert report_path.exists()
        assert report_path.stat().st_size > 0
    assert "cross_partition_duplicate_analysis" in result.split_summary
    assert "timestamp_boundary_comparison" in result.split_summary


def test_cross_partition_duplicate_analysis_detects_exact_nontime_and_conflicts() -> None:
    df = _make_synthetic_ulb_df(20, sorted_time=True)
    # 70/15/15 on 20 rows => train=[0..13], val=[14..16], test=[17..19].
    # Exact duplicate across train/val boundary (shared Time=130.0).
    df.loc[14] = df.loc[13]
    # Feature-identical WITH Time across val/test boundary, conflicting Class label.
    df.loc[17] = df.loc[16]
    df.loc[17, "Class"] = 1 - int(df.loc[16, "Class"])
    # Non-time feature-identical row across train/test (different Time, same V1..V28 + Amount).
    feature_cols = [*ULB_PCA_COLUMNS, "Amount"]
    df.loc[18, feature_cols] = df.loc[2, feature_cols]
    df.loc[18, "Class"] = df.loc[2, "Class"]
    # Three-way non-time duplicate (train=1, val=15, test=19).
    df.loc[15, feature_cols] = df.loc[1, feature_cols]
    df.loc[19, feature_cols] = df.loc[1, feature_cols]

    split = split_chronologically(
        df,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        group_boundary_timestamps=False,
    )
    analysis = analyze_cross_partition_duplicates(split)

    exact = analysis["exact_all_columns"]
    assert exact["cross_partition_group_count"] == 1
    assert exact["pairwise"]["train_validation"]["group_count"] == 1
    assert exact["pairwise"]["train_validation"]["combined_rows"] == 2
    assert exact["pairwise"]["validation_test"]["group_count"] == 0

    with_time = analysis["features_with_time"]
    assert with_time["cross_partition_group_count"] == 2
    assert with_time["pairwise"]["train_validation"]["group_count"] == 1
    assert with_time["pairwise"]["validation_test"]["group_count"] == 1
    assert with_time["pairwise"]["validation_test"]["conflicting_label_group_count"] == 1

    without_time = analysis["features_without_time"]
    assert without_time["pairwise"]["train_test"]["group_count"] >= 2
    assert without_time["pairwise"]["all_three"]["group_count"] == 1
    assert without_time["unique_cross_partition_rows_total"] >= 7


def test_timestamp_boundary_analysis_compares_grouped_options_without_mutating_split() -> None:
    df = _make_synthetic_ulb_df(20, sorted_time=True)
    # Tie 3 rows across validation/test boundary (indices 15, 16, 17).
    df.loc[15, "Time"] = 160.0
    df.loc[16, "Time"] = 160.0
    df.loc[17, "Time"] = 160.0
    df.loc[17, "Class"] = 1

    split = split_chronologically(
        df,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        group_boundary_timestamps=False,
    )
    val_before = split.validation.copy(deep=True)
    test_before = split.test.copy(deep=True)

    comparison = analyze_timestamp_boundaries(split, df)
    pd.testing.assert_frame_equal(split.validation, val_before)
    pd.testing.assert_frame_equal(split.test, test_before)

    assert comparison["validation_test"]["has_tied_boundary"] is True
    assert comparison["validation_test"]["boundary_time_seconds"] == 160.0
    assert len(comparison["validation_test"]["boundary_records"]) == 3

    options = comparison["options"]
    existing = options["existing_row_based"]
    to_earlier = options["grouped_boundary_to_earlier"]
    to_later = options["grouped_boundary_to_later"]

    assert existing["partitions"]["validation"]["row_count"] == 3
    assert existing["partitions"]["test"]["row_count"] == 3
    assert existing["strict_time_separation_val_test"] is False

    assert to_earlier["partitions"]["validation"]["row_count"] == 4
    assert to_earlier["partitions"]["test"]["row_count"] == 2
    assert to_earlier["strict_time_separation_val_test"] is True
    assert (
        to_earlier["partitions"]["validation"]["fraud_count"]
        + to_earlier["partitions"]["test"]["fraud_count"]
        == existing["partitions"]["validation"]["fraud_count"]
        + existing["partitions"]["test"]["fraud_count"]
    )

    assert to_later["partitions"]["validation"]["row_count"] == 1
    assert to_later["partitions"]["test"]["row_count"] == 5
    assert to_later["strict_time_separation_val_test"] is True
    assert (
        to_later["partitions"]["train"]["row_count"]
        + to_later["partitions"]["validation"]["row_count"]
        + to_later["partitions"]["test"]["row_count"]
        == 20
    )
