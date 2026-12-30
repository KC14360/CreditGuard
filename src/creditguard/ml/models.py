"""Supervised model builders and warning-aware fitting utilities (Day 3)."""

import time
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DEFAULT_RANDOM_STATE = 42
DEFAULT_LR_MAX_ITER = 1000
DEFAULT_LR_SOLVER = "lbfgs"
DEFAULT_LR_C = 1.0
DEFAULT_RF_N_ESTIMATORS = 200
DEFAULT_RF_MAX_DEPTH = 16
DEFAULT_RF_MIN_SAMPLES_LEAF = 2


@dataclass(frozen=True)
class ModelFitResult:
    """Result of fitting a sklearn Pipeline with explicit warning capture."""

    estimator: Pipeline
    fit_duration_seconds: float
    convergence_warning_count: int
    convergence_warning_messages: tuple[str, ...]
    other_warning_count: int
    other_warning_messages: tuple[str, ...]
    n_iter: list[int] | None = None


def build_logistic_regression_pipeline(
    *,
    random_state: int = DEFAULT_RANDOM_STATE,
    max_iter: int = DEFAULT_LR_MAX_ITER,
    solver: str = DEFAULT_LR_SOLVER,
    c_value: float = DEFAULT_LR_C,
) -> Pipeline:
    """Build Model A: StandardScaler + class-weighted LogisticRegression Pipeline."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=c_value,
                    class_weight="balanced",
                    solver=solver,
                    max_iter=max_iter,
                    random_state=random_state,
                ),
            ),
        ]
    )


def build_random_forest_pipeline(
    *,
    n_estimators: int = DEFAULT_RF_N_ESTIMATORS,
    max_depth: int | None = DEFAULT_RF_MAX_DEPTH,
    min_samples_leaf: int = DEFAULT_RF_MIN_SAMPLES_LEAF,
    random_state: int = DEFAULT_RANDOM_STATE,
    n_jobs: int = -1,
) -> Pipeline:
    """Build Model B: class-weighted RandomForestClassifier Pipeline.

    No scaler is required for tree-based splits; using Pipeline keeps the
    training, validation, artifact, and inference contract uniform across models.
    """
    return Pipeline(
        steps=[
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    class_weight="balanced_subsample",
                    random_state=random_state,
                    n_jobs=n_jobs,
                ),
            ),
        ]
    )


def describe_pipeline_config(pipeline: Pipeline) -> dict[str, Any]:
    """Extract clean JSON-serializable hyperparameters and preprocessing metadata."""
    steps = []
    for step_name, step_obj in pipeline.steps:
        raw_params = step_obj.get_params(deep=False)
        safe_params: dict[str, Any] = {}
        for key, value in raw_params.items():
            if isinstance(value, (str, int, float, bool)) or value is None:
                safe_params[key] = value
            else:
                safe_params[key] = str(value)
        steps.append(
            {
                "step_name": step_name,
                "class_name": type(step_obj).__name__,
                "params": safe_params,
            }
        )
    return {"steps": steps}


def fit_model_with_warning_capture(
    pipeline: Pipeline,
    x_train: pd.DataFrame,
    y_train: np.ndarray,
) -> ModelFitResult:
    """Fit a Pipeline on training data only while explicitly recording warnings."""
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        pipeline.fit(x_train, y_train)
    elapsed = time.perf_counter() - start

    conv_messages: list[str] = []
    other_messages: list[str] = []
    for record in caught:
        msg = f"{record.category.__name__}: {record.message}"
        if issubclass(record.category, ConvergenceWarning):
            conv_messages.append(msg)
        else:
            other_messages.append(msg)

    n_iter_attr = getattr(pipeline.named_steps.get("classifier"), "n_iter_", None)
    n_iter: list[int] | None = None
    if n_iter_attr is not None:
        n_iter = [int(v) for v in np.atleast_1d(n_iter_attr).tolist()]

    return ModelFitResult(
        estimator=pipeline,
        fit_duration_seconds=round(float(elapsed), 4),
        convergence_warning_count=len(conv_messages),
        convergence_warning_messages=tuple(conv_messages),
        other_warning_count=len(other_messages),
        other_warning_messages=tuple(other_messages),
        n_iter=n_iter,
    )
