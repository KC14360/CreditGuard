"""Leakage-safe chronological train/validation/test splitter for ULB data."""

import hashlib
from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

from creditguard.data.ulb_loader import ULB_REQUIRED_COLUMNS, ULB_TARGET_COLUMN


@dataclass(frozen=True)
class SplitBoundaries:
    """Recorded boundaries, class counts, and reproducibility hashes for a split."""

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
    train_legitimate_count: int = 0
    validation_legitimate_count: int = 0
    test_legitimate_count: int = 0
    train_fraud_prevalence: float = 0.0
    validation_fraud_prevalence: float = 0.0
    test_fraud_prevalence: float = 0.0
    boundary_tied_time_train_val: bool = False
    boundary_tied_count_train_val: int = 0
    boundary_tied_time_val_test: bool = False
    boundary_tied_count_val_test: int = 0
    train_row_id_sha256: str = ""
    validation_row_id_sha256: str = ""
    test_row_id_sha256: str = ""
    group_boundary_timestamps: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Convert split boundaries to a JSON-serializable dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class ChronologicalSplit:
    """Container for disjoint, chronologically ordered ULB partitions.

    Each partition preserves the original source DataFrame index as its row identity.
    """

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    boundaries: SplitBoundaries


def _hash_row_ids(index: pd.Index) -> str:
    """Compute a deterministic SHA-256 fingerprint of ordered original row IDs."""
    hasher = hashlib.sha256()
    for row_id in index:
        hasher.update(f"{row_id}\n".encode())
    return hasher.hexdigest()


def _class_counts(frame: pd.DataFrame) -> tuple[int, int, float]:
    """Return (legitimate_count, fraud_count, fraud_prevalence) for a partition."""
    fraud = int((frame[ULB_TARGET_COLUMN] == 1).sum())
    legit = int((frame[ULB_TARGET_COLUMN] == 0).sum())
    total = len(frame)
    prevalence = float(fraud / total) if total > 0 else 0.0
    return legit, fraud, prevalence


def _advance_past_tied_timestamp(
    sorted_df: pd.DataFrame,
    cut_index: int,
    *,
    max_allowed: int,
    boundary_name: str,
) -> int:
    """Advance a boundary index past all rows sharing the boundary Time value (Alt A)."""
    boundary_time = float(sorted_df["Time"].iloc[cut_index - 1])
    new_cut = cut_index
    while new_cut < len(sorted_df) and float(sorted_df["Time"].iloc[new_cut]) == boundary_time:
        new_cut += 1
    if new_cut > max_allowed:
        raise ValueError(
            f"Cannot enforce strict timestamp separation at {boundary_name} boundary "
            f"(Time={boundary_time}) without collapsing a downstream partition."
        )
    return new_cut


def split_chronologically(
    df: pd.DataFrame,
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    group_boundary_timestamps: bool = True,
) -> ChronologicalSplit:
    """Sort rows stably by elapsed Time and split into train, validation, and test.

    When group_boundary_timestamps=True (default, Alt A), any rows sharing an elapsed
    Time value at a split boundary are grouped into the earlier partition so that:
    - max(train.Time) < min(validation.Time)
    - max(validation.Time) < min(test.Time)

    Guarantees:
    - No random shuffling across time.
    - Original source DataFrame index is preserved in every partition.
    - Non-overlapping partitions covering 100% of rows.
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

    if not df.index.is_unique:
        raise ValueError(
            "Source DataFrame index must be unique to preserve original row identity."
        )

    total_rows = len(df)
    if total_rows < 3:
        raise ValueError("At least 3 rows are required to create train/validation/test splits.")

    # Stable mergesort preserves original file order for tied Time values while keeping index.
    sorted_df = df.loc[:, list(ULB_REQUIRED_COLUMNS)].sort_values(by="Time", kind="mergesort")

    n_train = max(1, int(total_rows * train_ratio))
    n_val = max(1, int(total_rows * val_ratio))
    if n_train + n_val >= total_rows:
        n_train = max(1, total_rows - 2)
        n_val = 1

    val_end = n_train + n_val
    if group_boundary_timestamps:
        n_train = _advance_past_tied_timestamp(
            sorted_df,
            n_train,
            max_allowed=total_rows - 2,
            boundary_name="train/validation",
        )
        target_val_end = max(n_train + 1, val_end)
        val_end = _advance_past_tied_timestamp(
            sorted_df,
            target_val_end,
            max_allowed=total_rows - 1,
            boundary_name="validation/test",
        )

    train_df = sorted_df.iloc[:n_train].copy()
    val_df = sorted_df.iloc[n_train:val_end].copy()
    test_df = sorted_df.iloc[val_end:].copy()

    train_legit, train_fraud, train_prev = _class_counts(train_df)
    val_legit, val_fraud, val_prev = _class_counts(val_df)
    test_legit, test_fraud, test_prev = _class_counts(test_df)

    train_max_time = float(train_df["Time"].max())
    val_min_time = float(val_df["Time"].min())
    val_max_time = float(val_df["Time"].max())
    test_min_time = float(test_df["Time"].min())

    tied_train_val = train_max_time == val_min_time
    tied_count_train_val = int((sorted_df["Time"] == val_min_time).sum()) if tied_train_val else 0
    tied_val_test = val_max_time == test_min_time
    tied_count_val_test = int((sorted_df["Time"] == test_min_time).sum()) if tied_val_test else 0

    boundaries = SplitBoundaries(
        total_rows=total_rows,
        train_rows=len(train_df),
        validation_rows=len(val_df),
        test_rows=len(test_df),
        train_ratio=train_ratio,
        validation_ratio=val_ratio,
        test_ratio=test_ratio,
        train_time_range=(float(train_df["Time"].min()), train_max_time),
        validation_time_range=(val_min_time, val_max_time),
        test_time_range=(test_min_time, float(test_df["Time"].max())),
        train_fraud_count=train_fraud,
        validation_fraud_count=val_fraud,
        test_fraud_count=test_fraud,
        test_start_index=val_end,
        test_end_index=total_rows,
        train_legitimate_count=train_legit,
        validation_legitimate_count=val_legit,
        test_legitimate_count=test_legit,
        train_fraud_prevalence=train_prev,
        validation_fraud_prevalence=val_prev,
        test_fraud_prevalence=test_prev,
        boundary_tied_time_train_val=tied_train_val,
        boundary_tied_count_train_val=tied_count_train_val,
        boundary_tied_time_val_test=tied_val_test,
        boundary_tied_count_val_test=tied_count_val_test,
        train_row_id_sha256=_hash_row_ids(train_df.index),
        validation_row_id_sha256=_hash_row_ids(val_df.index),
        test_row_id_sha256=_hash_row_ids(test_df.index),
        group_boundary_timestamps=group_boundary_timestamps,
    )

    return ChronologicalSplit(
        train=train_df,
        validation=val_df,
        test=test_df,
        boundaries=boundaries,
    )


def verify_chronological_split(
    split: ChronologicalSplit,
    source_df: pd.DataFrame,
) -> dict[str, Any]:
    """Independently verify non-overlap, ordering, identity preservation, and conservation."""
    train_ids = set(split.train.index)
    val_ids = set(split.validation.index)
    test_ids = set(split.test.index)
    source_ids = set(source_df.index)

    overlap_train_val = len(train_ids & val_ids)
    overlap_train_test = len(train_ids & test_ids)
    overlap_val_test = len(val_ids & test_ids)

    union_matches_source = (train_ids | val_ids | test_ids) == source_ids
    row_count_matches = (
        len(split.train) + len(split.validation) + len(split.test) == len(source_df)
    )

    train_sorted = bool(split.train["Time"].is_monotonic_increasing)
    val_sorted = bool(split.validation["Time"].is_monotonic_increasing)
    test_sorted = bool(split.test["Time"].is_monotonic_increasing)
    cross_train_val_ordered = bool(split.train["Time"].max() <= split.validation["Time"].min())
    cross_val_test_ordered = bool(split.validation["Time"].max() <= split.test["Time"].min())
    strict_train_val_ordered = bool(split.train["Time"].max() < split.validation["Time"].min())
    strict_val_test_ordered = bool(split.validation["Time"].max() < split.test["Time"].min())

    source_subset = source_df.loc[:, list(ULB_REQUIRED_COLUMNS)]
    identity_preserved = (
        union_matches_source
        and split.train.equals(source_subset.loc[split.train.index])
        and split.validation.equals(source_subset.loc[split.validation.index])
        and split.test.equals(source_subset.loc[split.test.index])
    )

    source_fraud = int((source_df[ULB_TARGET_COLUMN] == 1).sum())
    split_fraud = (
        split.boundaries.train_fraud_count
        + split.boundaries.validation_fraud_count
        + split.boundaries.test_fraud_count
    )
    fraud_conserved = source_fraud == split_fraud

    all_passed = all(
        [
            overlap_train_val == 0,
            overlap_train_test == 0,
            overlap_val_test == 0,
            union_matches_source,
            row_count_matches,
            train_sorted,
            val_sorted,
            test_sorted,
            cross_train_val_ordered,
            cross_val_test_ordered,
            (not split.boundaries.group_boundary_timestamps)
            or (strict_train_val_ordered and strict_val_test_ordered),
            identity_preserved,
            fraud_conserved,
        ]
    )

    return {
        "all_checks_passed": all_passed,
        "overlap_train_val": overlap_train_val,
        "overlap_train_test": overlap_train_test,
        "overlap_val_test": overlap_val_test,
        "union_matches_source": union_matches_source,
        "row_count_matches": row_count_matches,
        "train_time_monotonic": train_sorted,
        "validation_time_monotonic": val_sorted,
        "test_time_monotonic": test_sorted,
        "cross_train_val_ordered": cross_train_val_ordered,
        "cross_val_test_ordered": cross_val_test_ordered,
        "strict_cross_train_val_ordered": strict_train_val_ordered,
        "strict_cross_val_test_ordered": strict_val_test_ordered,
        "original_row_identity_preserved": identity_preserved,
        "fraud_label_count_conserved": fraud_conserved,
    }


def _partition_metadata(
    frame: pd.DataFrame,
    *,
    positional_start: int,
    positional_end: int,
    target_ratio: float,
    total_rows: int,
    row_id_sha256: str,
) -> dict[str, Any]:
    """Build JSON-safe summary metadata for a single chronological partition."""
    legit, fraud, prevalence = _class_counts(frame)
    row_ids = frame.index.tolist()
    return {
        "row_count": len(frame),
        "actual_ratio": round(len(frame) / total_rows, 6),
        "target_ratio": target_ratio,
        "positional_range_in_sorted_data": [positional_start, positional_end],
        "time_min_seconds": float(frame["Time"].min()),
        "time_max_seconds": float(frame["Time"].max()),
        "time_min_hours": round(float(frame["Time"].min()) / 3600.0, 4),
        "time_max_hours": round(float(frame["Time"].max()) / 3600.0, 4),
        "legitimate_count": legit,
        "fraud_count": fraud,
        "fraud_prevalence": round(prevalence, 8),
        "fraud_percentage": round(prevalence * 100.0, 6),
        "original_row_id_min": int(min(row_ids)),
        "original_row_id_max": int(max(row_ids)),
        "first_5_original_row_ids": [int(i) for i in row_ids[:5]],
        "last_5_original_row_ids": [int(i) for i in row_ids[-5:]],
        "row_id_sha256": row_id_sha256,
    }


def build_split_summary(
    split: ChronologicalSplit,
    source_df: pd.DataFrame,
) -> dict[str, Any]:
    """Create the complete JSON-serializable Day 2 split summary report."""
    b = split.boundaries
    verification = verify_chronological_split(split, source_df)
    strategy = (
        "chronological_stable_mergesort_on_Time_grouped_boundaries_alt_a"
        if b.group_boundary_timestamps
        else "chronological_stable_mergesort_on_Time"
    )
    return {
        "strategy": strategy,
        "group_boundary_timestamps": b.group_boundary_timestamps,
        "randomly_shuffled": False,
        "preprocessing_or_resampling_applied": False,
        "original_row_identity_column": "pandas.DataFrame.index (0-based CSV row index)",
        "total_rows": b.total_rows,
        "sqlite_demo_seeding_policy": (
            "Seed ONLY the untouched chronological test split in Day 5 (FastAPI and SQLite). "
            "Never insert train or validation rows into the demo database."
        ),
        "approved_duplicate_benchmark_policy": {
            "primary_training_split": "original training split with duplicates retained",
            "secondary_training_split": "deduplicated training-only copy (no Class peeking)",
            "comparison_split": "same untouched validation split",
            "validation_and_test_policy": "never deduplicate or modify validation or test data",
            "tie_breaking_rule": "never use Class to decide which duplicate to retain",
            "conflicting_labels_policy": "report conflicting-label duplicate groups separately",
            "selection_and_final_eval": (
                "select models and thresholds on validation only; "
                "evaluate the selected model once on the untouched test set"
            ),
        },
        "partitions": {
            "train": _partition_metadata(
                split.train,
                positional_start=0,
                positional_end=b.train_rows,
                target_ratio=b.train_ratio,
                total_rows=b.total_rows,
                row_id_sha256=b.train_row_id_sha256,
            ),
            "validation": _partition_metadata(
                split.validation,
                positional_start=b.train_rows,
                positional_end=b.train_rows + b.validation_rows,
                target_ratio=b.validation_ratio,
                total_rows=b.total_rows,
                row_id_sha256=b.validation_row_id_sha256,
            ),
            "test": _partition_metadata(
                split.test,
                positional_start=b.test_start_index,
                positional_end=b.test_end_index,
                target_ratio=b.test_ratio,
                total_rows=b.total_rows,
                row_id_sha256=b.test_row_id_sha256,
            ),
        },
        "boundary_ties": {
            "train_validation_tied_time": b.boundary_tied_time_train_val,
            "train_validation_rows_at_boundary_time": b.boundary_tied_count_train_val,
            "validation_test_tied_time": b.boundary_tied_time_val_test,
            "validation_test_rows_at_boundary_time": b.boundary_tied_count_val_test,
            "note": (
                "Stable mergesort preserves original CSV order when Time values tie "
                "across a split boundary; rows sharing an exact elapsed second are not "
                "shuffled across partitions."
            ),
        },
        "verification": verification,
    }
