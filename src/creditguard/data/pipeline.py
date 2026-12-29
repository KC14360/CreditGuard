"""Orchestration for Day 2 dataset validation, EDA, and chronological splitting."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from creditguard.data.audit import (
    analyze_cross_partition_duplicates,
    analyze_timestamp_boundaries,
)
from creditguard.data.eda import generate_eda_summary
from creditguard.data.splitter import (
    ChronologicalSplit,
    build_split_summary,
    split_chronologically,
)
from creditguard.data.ulb_loader import (
    ULB_REQUIRED_COLUMNS,
    DataQualityReport,
    DatasetProvenance,
    compute_file_provenance,
    load_ulb_dataset,
)


@dataclass(frozen=True)
class Day2PipelineResult:
    """Paths and in-memory summaries produced by the Day 2 data pipeline."""

    provenance: DatasetProvenance
    quality_report: DataQualityReport
    split: ChronologicalSplit
    validation_report: dict[str, Any]
    eda_summary: dict[str, Any]
    split_summary: dict[str, Any]
    validation_report_path: Path
    eda_report_path: Path
    split_report_path: Path


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write formatted, UTF-8 JSON with trailing newline (allow_nan=False for safety)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
    path.write_text(serialized + "\n", encoding="utf-8")


def _build_validation_payload(
    *,
    provenance: DatasetProvenance,
    quality_report: DataQualityReport,
    column_names: list[str],
) -> dict[str, Any]:
    """Assemble the complete JSON validation report payload."""
    quality_dict = quality_report.to_dict()
    schema_checks = {
        "required_columns_present": True,
        "required_column_count": len(ULB_REQUIRED_COLUMNS),
        "observed_column_count": quality_report.column_count,
        "observed_columns": column_names,
        "unexpected_columns": list(quality_report.unexpected_columns),
        "prohibited_sensitive_columns_detected": [],
        "all_required_columns_numeric_non_boolean": True,
    }
    quality_checks = {
        "missing_values_total": quality_report.missing_values_total,
        "infinite_values_total": quality_report.infinite_values_total,
        "invalid_class_count": quality_report.invalid_class_count,
        "negative_amount_count": quality_report.negative_amount_count,
        "negative_time_count": quality_report.negative_time_count,
        "amount_zero_count": quality_report.amount_zero_count,
        "duplicate_row_count": quality_report.duplicate_row_count,
        "duplicate_rows_in_groups": quality_report.duplicate_rows_in_groups,
        "duplicate_fraud_count": quality_report.duplicate_fraud_count,
        "duplicate_legitimate_count": quality_report.duplicate_legitimate_count,
        "feature_duplicate_row_count": quality_report.feature_duplicate_row_count,
        "conflicting_label_group_count": quality_report.conflicting_label_group_count,
        "is_time_sorted": quality_report.is_time_sorted,
        "time_out_of_order_count": quality_report.time_out_of_order_count,
    }
    return {
        "status": "passed_with_warnings" if quality_report.warnings else "passed",
        "strict_quality_mode": True,
        "provenance": provenance.to_dict(),
        "schema_checks": schema_checks,
        "quality_checks": quality_checks,
        "quality_report": quality_dict,
    }


def run_day2_pipeline(
    dataset_path: Path | str,
    reports_dir: Path | str,
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    display_path: str | None = None,
) -> Day2PipelineResult:
    """Validate ULB data, generate EDA, verify chronological 70/15/15 split, write JSONs.

    Never fabricates missing data, never mutates the source CSV, never trains models,
    and never seeds SQLite.
    """
    src_path = Path(dataset_path)
    out_dir = Path(reports_dir)

    df, quality_report = load_ulb_dataset(src_path, strict_quality=True)
    provenance = compute_file_provenance(src_path, display_path=display_path)
    eda_summary = generate_eda_summary(df, dataset_label=provenance.display_path)
    split = split_chronologically(
        df,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
    )
    split_summary = build_split_summary(split, df)
    split_summary["cross_partition_duplicate_analysis"] = analyze_cross_partition_duplicates(split)
    split_summary["timestamp_boundary_comparison"] = analyze_timestamp_boundaries(split, df)
    validation_report = _build_validation_payload(
        provenance=provenance,
        quality_report=quality_report,
        column_names=[str(col) for col in df.columns],
    )

    validation_path = out_dir / "data_validation.json"
    eda_path = out_dir / "eda_summary.json"
    split_path = out_dir / "split_summary.json"
    _write_json(validation_path, validation_report)
    _write_json(eda_path, eda_summary)
    _write_json(split_path, split_summary)

    return Day2PipelineResult(
        provenance=provenance,
        quality_report=quality_report,
        split=split,
        validation_report=validation_report,
        eda_summary=eda_summary,
        split_summary=split_summary,
        validation_report_path=validation_path,
        eda_report_path=eda_path,
        split_report_path=split_path,
    )
