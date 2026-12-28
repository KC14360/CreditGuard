"""Strict loader, schema validator, and data-quality checks for the ULB dataset."""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ULB_PCA_COLUMNS: tuple[str, ...] = tuple(f"V{i}" for i in range(1, 29))
ULB_FEATURE_COLUMNS: tuple[str, ...] = ("Time", *ULB_PCA_COLUMNS, "Amount")
ULB_TARGET_COLUMN: str = "Class"
ULB_REQUIRED_COLUMNS: tuple[str, ...] = (*ULB_FEATURE_COLUMNS, ULB_TARGET_COLUMN)

# Explicit guard against ingesting sensitive payment or personal data columns.
PROHIBITED_COLUMN_NAMES: frozenset[str] = frozenset(
    {
        "pan",
        "card_number",
        "cardnumber",
        "primary_account_number",
        "cvv",
        "cvc",
        "cvv2",
        "pin",
        "track_data",
        "track1",
        "track2",
        "password",
        "passwd",
        "secret",
        "api_key",
        "ssn",
        "account_number",
        "iban",
    }
)


class DatasetNotFoundError(FileNotFoundError):
    """Raised when the expected local ULB CSV dataset is not present."""


class DatasetValidationError(ValueError):
    """Raised when a loaded dataset fails schema or data-quality validation."""

    def __init__(self, message: str, issues: list[str] | None = None) -> None:
        super().__init__(message)
        self.issues: list[str] = list(issues) if issues else [message]


@dataclass(frozen=True)
class DataQualityReport:
    """Immutable summary of ULB dataset schema and data-quality checks."""

    row_count: int
    column_count: int
    missing_values_total: int
    missing_by_column: dict[str, int]
    infinite_values_total: int
    duplicate_row_count: int
    negative_amount_count: int
    negative_time_count: int
    invalid_class_count: int
    fraud_count: int
    legitimate_count: int
    fraud_prevalence: float
    time_min: float | None
    time_max: float | None
    amount_min: float | None
    amount_max: float | None
    is_time_sorted: bool
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Convert report to a JSON-serializable dictionary."""
        return asdict(self)


def _check_columns(df: pd.DataFrame) -> None:
    """Validate required ULB columns and reject prohibited sensitive columns."""
    issues: list[str] = []

    lower_to_original = {str(col).strip().lower(): str(col) for col in df.columns}
    prohibited_found = sorted(
        lower_to_original[name] for name in PROHIBITED_COLUMN_NAMES if name in lower_to_original
    )
    if prohibited_found:
        issues.append(
            "Prohibited sensitive column(s) detected: " + ", ".join(prohibited_found)
        )

    missing_cols = [col for col in ULB_REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        issues.append("Missing required ULB column(s): " + ", ".join(missing_cols))

    if issues:
        raise DatasetValidationError(
            "ULB dataset schema validation failed: " + "; ".join(issues),
            issues=issues,
        )


def validate_ulb_dataframe(
    df: pd.DataFrame,
    *,
    strict_quality: bool = True,
) -> DataQualityReport:
    """Validate a ULB DataFrame without mutating it and return a quality report.

    Raises DatasetValidationError if schema checks fail or (when strict_quality=True)
    if critical data-quality issues such as nulls, infinities, negative values, or
    invalid class labels are found.
    """
    _check_columns(df)

    if df.empty:
        raise DatasetValidationError(
            "ULB dataset is empty (0 rows).",
            issues=["Dataset contains 0 rows."],
        )

    extra_cols = [col for col in df.columns if col not in ULB_REQUIRED_COLUMNS]
    warnings: list[str] = []
    if extra_cols:
        extra_list = ", ".join(map(str, extra_cols))
        warnings.append(
            f"Unexpected extra column(s) ignored by feature contract: {extra_list}"
        )

    subset = df.loc[:, list(ULB_REQUIRED_COLUMNS)]

    non_numeric_cols = [
        col for col in ULB_REQUIRED_COLUMNS if not pd.api.types.is_numeric_dtype(subset[col])
    ]
    if non_numeric_cols:
        raise DatasetValidationError(
            "Non-numeric ULB column(s): " + ", ".join(non_numeric_cols),
            issues=[f"Non-numeric column(s): {', '.join(non_numeric_cols)}"],
        )

    missing_series = subset.isna().sum()
    missing_by_column = {
        str(col): int(count) for col, count in missing_series.items() if int(count) > 0
    }
    missing_total = int(missing_series.sum())

    values = subset.to_numpy(dtype=np.float64, copy=False)
    infinite_total = int(np.isinf(values).sum())

    duplicate_row_count = int(subset.duplicated().sum())
    if duplicate_row_count > 0:
        warnings.append(
            f"Detected {duplicate_row_count} exact duplicate row(s). "
            "Report counts explicitly; do not silently drop rows without documentation."
        )

    time_col = subset["Time"]
    amount_col = subset["Amount"]
    class_col = subset[ULB_TARGET_COLUMN]

    negative_time_count = int((time_col < 0).sum())
    negative_amount_count = int((amount_col < 0).sum())

    valid_class_mask = class_col.isin([0, 1]) & class_col.notna()
    invalid_class_count = int((~valid_class_mask).sum())

    fraud_count = int((class_col == 1).sum())
    legitimate_count = int((class_col == 0).sum())
    row_count = int(len(subset))
    fraud_prevalence = float(fraud_count / row_count) if row_count > 0 else 0.0

    is_time_sorted = bool(time_col.is_monotonic_increasing)
    if not is_time_sorted:
        warnings.append(
            "Rows are not monotonically sorted by Time; splitter will sort chronologically."
        )

    time_min = float(time_col.min()) if time_col.notna().any() else None
    time_max = float(time_col.max()) if time_col.notna().any() else None
    amount_min = float(amount_col.min()) if amount_col.notna().any() else None
    amount_max = float(amount_col.max()) if amount_col.notna().any() else None

    quality_issues: list[str] = []
    if missing_total > 0:
        quality_issues.append(f"Found {missing_total} missing value(s): {missing_by_column}")
    if infinite_total > 0:
        quality_issues.append(f"Found {infinite_total} infinite value(s).")
    if negative_time_count > 0:
        quality_issues.append(f"Found {negative_time_count} negative Time value(s).")
    if negative_amount_count > 0:
        quality_issues.append(f"Found {negative_amount_count} negative Amount value(s).")
    if invalid_class_count > 0:
        quality_issues.append(
            f"Found {invalid_class_count} invalid Class label(s); expected strictly {{0, 1}}."
        )

    if strict_quality and quality_issues:
        raise DatasetValidationError(
            "ULB dataset quality checks failed: " + "; ".join(quality_issues),
            issues=quality_issues,
        )

    return DataQualityReport(
        row_count=row_count,
        column_count=int(len(df.columns)),
        missing_values_total=missing_total,
        missing_by_column=missing_by_column,
        infinite_values_total=infinite_total,
        duplicate_row_count=duplicate_row_count,
        negative_amount_count=negative_amount_count,
        negative_time_count=negative_time_count,
        invalid_class_count=invalid_class_count,
        fraud_count=fraud_count,
        legitimate_count=legitimate_count,
        fraud_prevalence=fraud_prevalence,
        time_min=time_min,
        time_max=time_max,
        amount_min=amount_min,
        amount_max=amount_max,
        is_time_sorted=is_time_sorted,
        warnings=tuple(warnings),
    )


def load_ulb_dataset(
    path: Path | str = Path("data/raw/creditcard.csv"),
    *,
    strict_quality: bool = True,
) -> tuple[pd.DataFrame, DataQualityReport]:
    """Load the local ULB CSV dataset and validate schema & data quality.

    Never fabricates missing data and never mutates the source CSV file.
    """
    dataset_path = Path(path)
    if not dataset_path.exists():
        raise DatasetNotFoundError(
            f"ULB dataset not found at '{dataset_path}'. "
            "Download the public ULB Credit Card Fraud Detection CSV ('creditcard.csv') "
            "and place it at 'data/raw/creditcard.csv'. "
            "See DATA_NOTICE.md and docs/dataset_manifest.md for provenance and licensing. "
            "Do not commit raw datasets to Git."
        )

    if not dataset_path.is_file():
        raise DatasetNotFoundError(
            f"Expected ULB dataset file at '{dataset_path}', but path is not a regular file."
        )

    try:
        df = pd.read_csv(dataset_path)
    except pd.errors.EmptyDataError as exc:
        raise DatasetValidationError(
            f"ULB dataset file '{dataset_path}' is empty.",
            issues=["CSV file contains no data."],
        ) from exc

    report = validate_ulb_dataframe(df, strict_quality=strict_quality)
    return df, report
