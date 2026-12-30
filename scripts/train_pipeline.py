"""CLI runner for CreditGuard Day 3 supervised fraud classification."""

import sys

from creditguard.config import get_settings
from creditguard.data.ulb_loader import DatasetNotFoundError, DatasetValidationError
from creditguard.ml.pipeline import run_day3_pipeline


def main() -> int:
    settings = get_settings()
    try:
        result = run_day3_pipeline(
            dataset_path=settings.ulb_dataset_path,
            models_dir=settings.model_dir,
            reports_dir=settings.reports_dir,
            display_path=str(settings.ulb_dataset_path),
            train_ratio=settings.train_ratio,
            val_ratio=settings.val_ratio,
            test_ratio=settings.test_ratio,
        )
    except (DatasetNotFoundError, DatasetValidationError) as exc:
        print(f"Day 3 pipeline failed: {exc}", file=sys.stderr)
        return 1

    val = result.validation_summary
    test = result.test_summary
    print("Day 3 supervised training complete.")
    print(f"  Selected model: {result.selected_model_key} ({result.selected_training_variant})")
    print(f"  Selected threshold (validation only): {result.selected_threshold}")
    print(
        "  Validation metrics: "
        f"AP={val['average_precision']}, ROC-AUC={val['roc_auc']}, "
        f"P={val['precision']}, R={val['recall']}, F1={val['f1_score']}, "
        f"FP={val['false_positives']}, FN={val['false_negatives']}"
    )
    print(
        "  Test metrics (single untouched eval): "
        f"AP={test['average_precision']}, ROC-AUC={test['roc_auc']}, "
        f"P={test['precision']}, R={test['recall']}, F1={test['f1_score']}, "
        f"FP={test['false_positives']}, FN={test['false_negatives']}"
    )
    print(f"  Saved artifact: {result.artifact_path}")
    print(f"  Saved manifest: {result.manifest_path}")
    print(f"  Reports: {result.comparison_report_path}, {result.evaluation_report_path}, "
          f"{result.duplicate_report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
