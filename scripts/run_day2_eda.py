"""Run CreditGuard Day 2 dataset validation, EDA, and chronological split reporting."""

from creditguard.config import get_settings
from creditguard.data import DatasetNotFoundError, run_day2_pipeline


def main() -> None:
    settings = get_settings()
    try:
        result = run_day2_pipeline(
            settings.ulb_dataset_path,
            settings.reports_dir,
            train_ratio=settings.train_ratio,
            val_ratio=settings.val_ratio,
            test_ratio=settings.test_ratio,
            display_path=str(settings.ulb_dataset_path),
        )
    except DatasetNotFoundError as exc:
        print(f"VALIDATION PENDING: {exc}")
        raise SystemExit(1) from exc

    b = result.split.boundaries
    q = result.quality_report
    print(f"Dataset validated: {result.provenance.display_path}")
    print(f"Size: {result.provenance.size_bytes:,} bytes | SHA-256: {result.provenance.sha256}")
    print(
        f"Rows: {q.row_count:,} | Columns: {q.column_count} | "
        f"Fraud: {q.fraud_count:,} ({q.fraud_prevalence * 100:.4f}%)"
    )
    print(
        f"Exact duplicates: {q.duplicate_row_count:,} "
        f"(rows in groups: {q.duplicate_rows_in_groups:,}, "
        f"conflicting label groups: {q.conflicting_label_group_count:,})"
    )
    print(
        f"Split (70/15/15): train={b.train_rows:,} (fraud={b.train_fraud_count:,}), "
        f"val={b.validation_rows:,} (fraud={b.validation_fraud_count:,}), "
        f"test={b.test_rows:,} (fraud={b.test_fraud_count:,})"
    )
    verified = result.split_summary["verification"]["all_checks_passed"]
    print(f"Split verification passed: {verified}")
    print(f"Reports written to: {settings.reports_dir}")


if __name__ == "__main__":
    main()
