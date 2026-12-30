"""Versioned joblib artifact persistence and schema-validated inference helpers."""

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from creditguard.data.ulb_loader import ULB_TARGET_COLUMN
from creditguard.ml.evaluation import (
    VALID_SCORE_TYPES,
    build_predictions_frame,
    validate_threshold,
)
from creditguard.ml.features import ORIGINAL_ROW_ID_COLUMN, validate_feature_matrix

MODEL_VERSION = "day3-supervised-1.0.0"
REQUIRED_METADATA_KEYS: tuple[str, ...] = (
    "model_version",
    "model_key",
    "model_name",
    "training_variant",
    "feature_names",
    "feature_order",
    "target_column",
    "metadata_columns",
    "selected_threshold",
    "score_type",
)
_FORBIDDEN_FEATURES: frozenset[str] = frozenset({ULB_TARGET_COLUMN, ORIGINAL_ROW_ID_COLUMN})


def _validate_feature_sequence(value: Any, *, field_name: str) -> list[str]:
    """Validate that a feature schema field is a non-empty list/tuple of unique names."""
    if not isinstance(value, (list, tuple)) or len(value) == 0:
        raise ValueError(f"Metadata field '{field_name}' must be a non-empty list or tuple.")
    names: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(
                f"Metadata field '{field_name}' must contain only non-empty strings."
            )
        names.append(item)
    if len(set(names)) != len(names):
        raise ValueError(f"Metadata field '{field_name}' contains duplicate feature names.")
    forbidden = [name for name in names if name in _FORBIDDEN_FEATURES]
    if forbidden:
        raise ValueError(
            f"Metadata field '{field_name}' contains forbidden non-feature column(s): "
            + ", ".join(forbidden)
        )
    return names


def _validate_artifact_metadata(metadata: Any) -> dict[str, Any]:
    """Validate artifact metadata structure, schema, threshold, and score_type."""
    if not isinstance(metadata, dict):
        raise ValueError("Model artifact 'metadata' must be a dictionary.")

    missing = [key for key in REQUIRED_METADATA_KEYS if key not in metadata]
    if missing:
        raise ValueError("Model artifact metadata missing required key(s): " + ", ".join(missing))

    feature_names = _validate_feature_sequence(
        metadata["feature_names"], field_name="feature_names"
    )
    feature_order = _validate_feature_sequence(
        metadata["feature_order"], field_name="feature_order"
    )
    if feature_names != feature_order:
        raise ValueError("Metadata 'feature_names' and 'feature_order' must match exactly.")

    validate_threshold(metadata["selected_threshold"])

    score_type = metadata["score_type"]
    if not isinstance(score_type, str) or score_type not in VALID_SCORE_TYPES:
        raise ValueError(
            f"Invalid metadata 'score_type' {score_type!r}; "
            f"expected one of {sorted(VALID_SCORE_TYPES)}."
        )

    return metadata


def _validate_fitted_pipeline(pipeline: Any) -> Pipeline:
    """Confirm artifact pipeline is a non-empty fitted scikit-learn Pipeline."""
    if not isinstance(pipeline, Pipeline):
        raise ValueError("Model artifact 'pipeline' must be a scikit-learn Pipeline instance.")
    if not pipeline.steps:
        raise ValueError("Model artifact 'pipeline' must contain at least one step.")

    for step_name, step_obj in pipeline.steps:
        if step_obj is None or step_obj == "passthrough":
            continue
        try:
            check_is_fitted(step_obj)
        except (NotFittedError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Model artifact pipeline step '{step_name}' is not fitted or invalid."
            ) from exc

    return pipeline


def save_model_artifact(
    pipeline: Pipeline,
    metadata: dict[str, Any],
    artifact_path: Path | str,
    *,
    manifest_path: Path | str | None = None,
) -> Path:
    """Save a fitted Pipeline and strict schema metadata as a versioned joblib artifact."""
    validated_pipeline = _validate_fitted_pipeline(pipeline)
    validated_metadata = _validate_artifact_metadata(metadata)

    out_path = Path(artifact_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "pipeline": validated_pipeline,
        "metadata": dict(validated_metadata),
    }
    joblib.dump(payload, out_path)

    if manifest_path is not None:
        m_path = Path(manifest_path)
        m_path.parent.mkdir(parents=True, exist_ok=True)
        m_path.write_text(
            json.dumps(validated_metadata, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    return out_path


def load_model_artifact(artifact_path: Path | str) -> dict[str, Any]:
    """Load and strictly validate a trusted local CreditGuard joblib model artifact.

    Security note: joblib deserialization uses pickle and is only safe for trusted
    local artifacts generated by this pipeline. Never load arbitrary user-supplied
    joblib files.
    """
    path = Path(artifact_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Model artifact not found at '{path}'.")

    loaded = joblib.load(path)
    if not isinstance(loaded, dict):
        raise ValueError("Invalid model artifact structure; expected a dictionary.")

    missing_top = [key for key in ("pipeline", "metadata") if key not in loaded]
    if missing_top:
        raise ValueError(
            "Invalid model artifact structure; missing required key(s): " + ", ".join(missing_top)
        )

    _validate_fitted_pipeline(loaded["pipeline"])
    _validate_artifact_metadata(loaded["metadata"])
    return loaded


def predict_with_artifact(
    artifact: dict[str, Any],
    df: pd.DataFrame,
    *,
    threshold: float | None = None,
) -> pd.DataFrame:
    """Score input records using the saved Pipeline and exact expected feature schema.

    Preserves df.index as original_row_id and never passes Class or original_row_id
    to the underlying estimator.
    """
    if not isinstance(artifact, dict) or "pipeline" not in artifact or "metadata" not in artifact:
        raise ValueError("Invalid model artifact structure; expected 'pipeline' and 'metadata'.")
    if not df.index.is_unique:
        raise ValueError("Input DataFrame index must be unique to preserve original_row_id.")

    metadata = _validate_artifact_metadata(artifact["metadata"])
    effective_threshold = validate_threshold(
        metadata["selected_threshold"] if threshold is None else threshold
    )

    feature_order = tuple(metadata["feature_order"])
    x_df = validate_feature_matrix(df, feature_columns=feature_order)

    pipeline = _validate_fitted_pipeline(artifact["pipeline"])
    scores = pipeline.predict_proba(x_df)[:, 1]
    return build_predictions_frame(
        df.index.to_numpy(copy=True),
        scores,
        threshold=effective_threshold,
        score_type=metadata["score_type"],
    )
