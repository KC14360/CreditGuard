"""Leakage-safe chronological train/validation/test splitter for ULB data."""

from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

from creditguard.data.ulb_loader import ULB_REQUIRED_COLUMNS, ULB_TARGET_COLUMN


@dataclass(frozen=True)
class SplitBoundaries:
    """Recorded boundaries and class counts for a chronological split."""

    total_rows: int
    train_rows: int
    validation_rows: int
    test_rows: int
    train_ratio: float
    validation_ratio: float
    test_ratio: float
    train_time_range: tuple[float, float]
    validation_time_range: tuple[float, float]
    test_time_range: tuple[float, float]
    train_fraud_count: int
    validation_fraud_count: int
    test_fraud_count: int
    test_start_index: int
    test_end_index: int

    def to_dict(self) -> dict[str, Any]:
        """Convert split boundaries to a JSON-serializable dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class ChronologicalSplit:
    """Container for disjoint, chronologically ordered ULB partitions."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    boundaries: SplitBoundaries


def split_chronologically(
    df: pd.DataFrame,
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> ChronologicalSplit:
    """Sort rows stably by elapsed Time and split into train, validation, and test.

    Guarantees:
    - No random shuffling across time.
    - Non-overlapping partitions covering 100% of rows.
    - max(train.Time) <= min(validation.Time) and max(validation.Time) <= min(test.Time).
    - Source DataFrame is not mutated.
    """
    if train_ratio <= 0 or val_ratio <= 0 or test_ratio <= 0:
        raise ValueError("All split ratios must be strictly positive.")

    ratio_sum = train_ratio + val_ratio + test_ratio
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0 (got {ratio_sum:.6f}).")

    missing = [col for col in ULB_REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError("Missing required column(s) for split: " + ", ".join(missing))

    total_rows = len(df)
    if total_rows < 3:
        raise ValueError("At least 3 rows are required to create train/validation/test splits.")

    # Stable mergesort preserves original file order for tied Time values.
    sorted_df = (
        df.loc[:, list(ULB_REQUIRED_COLUMNS)]
        .sort_values(by="Time", kind="mergesort")
        .reset_index(drop=True)
    )

    n_train = max(1, int(total_rows * train_ratio))
    n_val = max(1, int(total_rows * val_ratio))
    if n_train + n_val >= total_rows:
        n_train = max(1, total_rows - 2)
        n_val = 1

    train_df = sorted_df.iloc[:n_train].copy()
    val_df = sorted_df.iloc[n_train : n_train + n_val].copy()
    test_df = sorted_df.iloc[n_train + n_val :].copy()

    boundaries = SplitBoundaries(
        total_rows=total_rows,
        train_rows=len(train_df),
        validation_rows=len(val_df),
        test_rows=len(test_df),
        train_ratio=train_ratio,
        validation_ratio=val_ratio,
        test_ratio=test_ratio,
        train_time_range=(float(train_df["Time"].min()), float(train_df["Time"].max())),
        validation_time_range=(float(val_df["Time"].min()), float(val_df["Time"].max())),
        test_time_range=(float(test_df["Time"].min()), float(test_df["Time"].max())),
        train_fraud_count=int((train_df[ULB_TARGET_COLUMN] == 1).sum()),
        validation_fraud_count=int((val_df[ULB_TARGET_COLUMN] == 1).sum()),
        test_fraud_count=int((test_df[ULB_TARGET_COLUMN] == 1).sum()),
        test_start_index=n_train + n_val,
        test_end_index=total_rows,
    )

    return ChronologicalSplit(
        train=train_df,
        validation=val_df,
        test=test_df,
        boundaries=boundaries,
    )
