"""CLI runner for CreditGuard Day 4 Isolation Forest and combined risk engine."""

import sys
from pathlib import Path

from creditguard.config import get_settings
from creditguard.data.ulb_loader import DatasetNotFoundError, DatasetValidationError
from creditguard.ml.day4_pipeline import run_day4_pipeline

DEFAULT_DAY3_ARTIFACT_NAME = "supervised_v1.0.0_random_forest_original.joblib"


def main() -> int:
    settings = get_settings()
    supervised_artifact_path = Path(settings.model_dir) / DEFAULT_DAY3_ARTIFACT_NAME
    try:
        result = run_day4_pipeline(
            dataset_path=settings.ulb_dataset_path,
            supervised_artifact_path=supervised_artifact_path,
            models_dir=settings.model_dir,
            reports_dir=settings.reports_dir,
            display_path=str(settings.ulb_dataset_path),
            train_ratio=settings.train_ratio,
            val_ratio=settings.val_ratio,
            test_ratio=settings.test_ratio,
        )
    except (DatasetNotFoundError, DatasetValidationError, FileNotFoundError) as exc:
        print(f"Day 4 pipeline failed: {exc}", file=sys.stderr)
        return 1

    val = result.validation_summary
    test = result.test_summary
    print("Day 4 Isolation Forest & combined risk-engine run complete.")
    print(
        f"  Validation combined ranking: AP={val['combined_ranking']['average_precision']}, "
        f"ROC-AUC={val['combined_ranking']['roc_auc']}, "
        f"ISO AP={val['anomaly_ranking']['average_precision']}, "
        f"Bands={val['band_counts']}"
    )
    print(
        f"  Test combined ranking (read-only): AP={test['combined_ranking']['average_precision']}, "
        f"ROC-AUC={test['combined_ranking']['roc_auc']}, "
        f"ISO AP={test['anomaly_ranking']['average_precision']}, "
        f"Bands={test['band_counts']}"
    )
    print(f"  Saved artifact: {result.artifact_path}")
    print(f"  Saved manifest: {result.manifest_path}")
    print(f"  Reports: {result.anomaly_report_path}, {result.risk_engine_report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
