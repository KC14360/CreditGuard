"""Read-only cross-partition duplicate and timestamp-boundary audits for ULB splits."""

from typing import Any

import pandas as pd

from creditguard.data.splitter import ChronologicalSplit
from creditguard.data.ulb_loader import (
    ULB_FEATURE_COLUMNS,
    ULB_PCA_COLUMNS,
    ULB_REQUIRED_COLUMNS,
    ULB_TARGET_COLUMN,
)

NON_TIME_FEATURE_COLUMNS: tuple[str, ...] = (*ULB_PCA_COLUMNS, "Amount")
_PART_COL = "_cg_partition"


def _tag_split(split: ChronologicalSplit) -> pd.DataFrame:
    """Combine split partitions with a temporary partition label without mutating inputs."""
    return pd.concat(
        [
            split.train.assign(**{_PART_COL: "train"}),
            split.validation.assign(**{_PART_COL: "validation"}),
            split.test.assign(**{_PART_COL: "test"}),
        ]
    )


def _pair_stats(
    stats: pd.DataFrame, col_a: str, col_b: str, n_a: str, n_b: str
) -> dict[str, Any]:
    """Aggregate cross-partition duplicate counts for a pair of partitions."""
    sub = stats.loc[stats[col_a] & stats[col_b]]
    conf = sub.loc[sub["n_classes"] > 1]
    return {
        "group_count": int(len(sub)),
        f"rows_in_{col_a[4:]}": int(sub[n_a].sum()),
        f"rows_in_{col_b[4:]}": int(sub[n_b].sum()),
        "combined_rows": int((sub[n_a] + sub[n_b]).sum()),
        "fraud_rows": int(sub["fraud_rows"].sum()),
        "conflicting_label_group_count": int(len(conf)),
        "conflicting_label_rows": int((conf[n_a] + conf[n_b]).sum()),
    }


def _empty_duplicate_scope(cols: tuple[str, ...]) -> dict[str, Any]:
    """Return zeroed duplicate audit payload when no duplicate groups exist."""
    empty_pair = {
        "group_count": 0,
        "combined_rows": 0,
        "fraud_rows": 0,
        "conflicting_label_group_count": 0,
        "conflicting_label_rows": 0,
    }
    return {
        "columns": list(cols),
        "total_rows_in_duplicate_groups": 0,
        "total_duplicate_group_count": 0,
        "cross_partition_group_count": 0,
        "unique_cross_partition_rows_total": 0,
        "unique_cross_partition_rows_by_partition": {"train": 0, "validation": 0, "test": 0},
        "cross_partition_fraud_rows": 0,
        "total_conflicting_label_group_count": 0,
        "pairwise": {
            "train_validation": {**empty_pair, "rows_in_train": 0, "rows_in_validation": 0},
            "train_test": {**empty_pair, "rows_in_train": 0, "rows_in_test": 0},
            "validation_test": {**empty_pair, "rows_in_validation": 0, "rows_in_test": 0},
            "all_three": {
                "group_count": 0,
                "combined_rows": 0,
                "fraud_rows": 0,
                "conflicting_label_group_count": 0,
            },
        },
        "within_partition_only": {
            name: {
                "group_count": 0,
                "rows_in_groups": 0,
                "extra_duplicate_rows": 0,
                "fraud_rows_in_groups": 0,
            }
            for name in ("train", "validation", "test")
        },
    }


def _analyze_duplicate_scope(tagged: pd.DataFrame, cols: tuple[str, ...]) -> dict[str, Any]:
    """Compute within- and cross-partition duplicate statistics for a column subset."""
    dup_mask = tagged.duplicated(subset=list(cols), keep=False)
    dup_df = tagged.loc[dup_mask]
    if dup_df.empty:
        return _empty_duplicate_scope(cols)

    grouped = dup_df.groupby(list(cols), sort=False, dropna=False)
    stats = grouped.agg(
        total_rows=(_PART_COL, "size"),
        n_parts=(_PART_COL, "nunique"),
        has_train=(_PART_COL, lambda s: bool((s == "train").any())),
        has_validation=(_PART_COL, lambda s: bool((s == "validation").any())),
        has_test=(_PART_COL, lambda s: bool((s == "test").any())),
        n_train=(_PART_COL, lambda s: int((s == "train").sum())),
        n_validation=(_PART_COL, lambda s: int((s == "validation").sum())),
        n_test=(_PART_COL, lambda s: int((s == "test").sum())),
        n_classes=(ULB_TARGET_COLUMN, "nunique"),
        fraud_rows=(ULB_TARGET_COLUMN, lambda s: int((s == 1).sum())),
    )

    cross_mask = grouped[_PART_COL].transform("nunique") > 1
    cross_rows = dup_df.loc[cross_mask]
    by_part_counts = cross_rows[_PART_COL].value_counts().to_dict()

    all_three_sub = stats.loc[stats["has_train"] & stats["has_validation"] & stats["has_test"]]
    within_only: dict[str, dict[str, int]] = {}
    for name in ("train", "validation", "test"):
        sub = stats.loc[(stats["n_parts"] == 1) & stats[f"has_{name}"]]
        n_col = f"n_{name}"
        within_only[name] = {
            "group_count": int(len(sub)),
            "rows_in_groups": int(sub[n_col].sum()),
            "extra_duplicate_rows": int((sub[n_col] - 1).sum()),
            "fraud_rows_in_groups": int(sub["fraud_rows"].sum()),
        }

    return {
        "columns": list(cols),
        "total_rows_in_duplicate_groups": int(len(dup_df)),
        "total_duplicate_group_count": int(len(stats)),
        "cross_partition_group_count": int((stats["n_parts"] > 1).sum()),
        "unique_cross_partition_rows_total": int(len(cross_rows)),
        "unique_cross_partition_rows_by_partition": {
            "train": int(by_part_counts.get("train", 0)),
            "validation": int(by_part_counts.get("validation", 0)),
            "test": int(by_part_counts.get("test", 0)),
        },
        "cross_partition_fraud_rows": int((cross_rows[ULB_TARGET_COLUMN] == 1).sum()),
        "total_conflicting_label_group_count": int((stats["n_classes"] > 1).sum()),
        "pairwise": {
            "train_validation": _pair_stats(
                stats, "has_train", "has_validation", "n_train", "n_validation"
            ),
            "train_test": _pair_stats(stats, "has_train", "has_test", "n_train", "n_test"),
            "validation_test": _pair_stats(
                stats, "has_validation", "has_test", "n_validation", "n_test"
            ),
            "all_three": {
                "group_count": int(len(all_three_sub)),
                "combined_rows": int(all_three_sub["total_rows"].sum()),
                "fraud_rows": int(all_three_sub["fraud_rows"].sum()),
                "conflicting_label_group_count": int((all_three_sub["n_classes"] > 1).sum()),
            },
        },
        "within_partition_only": within_only,
    }


def analyze_cross_partition_duplicates(split: ChronologicalSplit) -> dict[str, Any]:
    """Audit exact, time-included, and non-time duplicate groups across split partitions."""
    tagged = _tag_split(split)
    exact_report = _analyze_duplicate_scope(tagged, ULB_REQUIRED_COLUMNS)
    with_time_report = _analyze_duplicate_scope(tagged, ULB_FEATURE_COLUMNS)
    without_time_report = _analyze_duplicate_scope(tagged, NON_TIME_FEATURE_COLUMNS)

    exact_extra_by_part: dict[str, dict[str, int]] = {}
    for name, frame in (
        ("train", split.train),
        ("validation", split.validation),
        ("test", split.test),
    ):
        dup_first = frame.duplicated(subset=list(ULB_REQUIRED_COLUMNS), keep="first")
        exact_extra_by_part[name] = {
            "extra_duplicate_rows": int(dup_first.sum()),
            "extra_duplicate_fraud_rows": int((frame.loc[dup_first, ULB_TARGET_COLUMN] == 1).sum()),
            "extra_duplicate_legitimate_rows": int(
                (frame.loc[dup_first, ULB_TARGET_COLUMN] == 0).sum()
            ),
        }

    return {
        "note": (
            "Pairwise counts can overlap when a duplicate group appears in all three partitions. "
            "Use unique_cross_partition_rows_total for deduplicated row totals."
        ),
        "exact_all_columns": exact_report,
        "exact_extra_duplicates_within_partition": exact_extra_by_part,
        "features_with_time": with_time_report,
        "features_without_time": without_time_report,
    }


def _describe_partition_option(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, Any]:
    """Summarize partition counts, class distributions, and strict time separation."""
    partitions: dict[str, dict[str, Any]] = {}
    for name, frame in (("train", train_df), ("validation", val_df), ("test", test_df)):
        fraud = int((frame[ULB_TARGET_COLUMN] == 1).sum())
        legit = int((frame[ULB_TARGET_COLUMN] == 0).sum())
        total = len(frame)
        partitions[name] = {
            "row_count": total,
            "legitimate_count": legit,
            "fraud_count": fraud,
            "fraud_percentage": round((fraud / total) * 100.0, 6) if total > 0 else 0.0,
            "time_min_seconds": float(frame["Time"].min()),
            "time_max_seconds": float(frame["Time"].max()),
        }
    return {
        "partitions": partitions,
        "strict_time_separation_train_val": bool(train_df["Time"].max() < val_df["Time"].min()),
        "strict_time_separation_val_test": bool(val_df["Time"].max() < test_df["Time"].min()),
    }


def _boundary_records(
    tagged: pd.DataFrame,
    exact_dup_mask: pd.Series,
    nontime_dup_mask: pd.Series,
    boundary_time: float,
) -> list[dict[str, Any]]:
    """List records sharing an exact boundary timestamp with duplicate flags."""
    rows = tagged.loc[tagged["Time"] == boundary_time]
    return [
        {
            "original_row_id": int(row_id),
            "time_seconds": float(row["Time"]),
            "amount": float(row["Amount"]),
            "class_label": int(row[ULB_TARGET_COLUMN]),
            "assigned_partition": str(row[_PART_COL]),
            "in_exact_duplicate_group": bool(exact_dup_mask.loc[row_id]),
            "in_nontime_feature_duplicate_group": bool(nontime_dup_mask.loc[row_id]),
        }
        for row_id, row in rows.iterrows()
    ]


def analyze_timestamp_boundaries(
    split: ChronologicalSplit,
    source_df: pd.DataFrame,
) -> dict[str, Any]:
    """Inspect tied boundary timestamps and compare row-based vs grouped split options."""
    tagged = _tag_split(split)
    exact_dup_mask = tagged.duplicated(subset=list(ULB_REQUIRED_COLUMNS), keep=False)
    nontime_dup_mask = tagged.duplicated(subset=list(NON_TIME_FEATURE_COLUMNS), keep=False)

    sorted_df = source_df.loc[:, list(ULB_REQUIRED_COLUMNS)].sort_values(
        by="Time", kind="mergesort"
    )
    train_end = len(split.train)
    val_end = train_end + len(split.validation)

    tv_tied = bool(split.train["Time"].max() == split.validation["Time"].min())
    vt_tied = bool(split.validation["Time"].max() == split.test["Time"].min())
    tv_time = float(split.validation["Time"].min()) if tv_tied else None
    vt_time = float(split.test["Time"].min()) if vt_tied else None

    tv_earlier, tv_later = train_end, train_end
    if tv_time is not None:
        tv_positions = sorted_df.index.get_indexer(sorted_df.index[sorted_df["Time"] == tv_time])
        tv_earlier, tv_later = int(tv_positions.max()) + 1, int(tv_positions.min())

    vt_earlier, vt_later = val_end, val_end
    if vt_time is not None:
        vt_positions = sorted_df.index.get_indexer(sorted_df.index[sorted_df["Time"] == vt_time])
        vt_earlier, vt_later = int(vt_positions.max()) + 1, int(vt_positions.min())

    return {
        "existing_split_modified": False,
        "train_validation": {
            "has_tied_boundary": tv_tied,
            "boundary_time_seconds": tv_time,
            "boundary_records": (
                _boundary_records(tagged, exact_dup_mask, nontime_dup_mask, tv_time)
                if tv_time is not None
                else []
            ),
        },
        "validation_test": {
            "has_tied_boundary": vt_tied,
            "boundary_time_seconds": vt_time,
            "boundary_records": (
                _boundary_records(tagged, exact_dup_mask, nontime_dup_mask, vt_time)
                if vt_time is not None
                else []
            ),
        },
        "options": {
            "existing_row_based": _describe_partition_option(
                split.train, split.validation, split.test
            ),
            "grouped_boundary_to_earlier": _describe_partition_option(
                sorted_df.iloc[:tv_earlier],
                sorted_df.iloc[tv_earlier:vt_earlier],
                sorted_df.iloc[vt_earlier:],
            ),
            "grouped_boundary_to_later": _describe_partition_option(
                sorted_df.iloc[:tv_later],
                sorted_df.iloc[tv_later:vt_later],
                sorted_df.iloc[vt_later:],
            ),
        },
    }
