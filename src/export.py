"""Export the trained logistic regression model for the static web demo."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import (
    CATEGORICAL_FEATURES,
    DOCS_DIR,
    DOCS_FIGURES_DIR,
    FEATURE_COLUMNS,
    FIGURES_DIR,
    MODELS_DIR,
    NUMERIC_FEATURES,
)
from src.models import transformed_feature_names


def _json_ready(value):
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def export_logistic_model(
    pipeline: Pipeline,
    metrics_payload: dict,
    parity_frame: pd.DataFrame,
    path: Path | None = None,
) -> dict:
    """Serialize scaler, encoder, and logistic weights for exact JS inference."""
    prep = pipeline.named_steps["prep"]
    clf = pipeline.named_steps["clf"]
    scaler = prep.named_transformers_["num"]
    encoder = prep.named_transformers_["cat"]

    sample = parity_frame[FEATURE_COLUMNS].head(25).copy()
    python_proba = pipeline.predict_proba(sample)[:, 1]

    payload = {
        "model_type": "logistic_regression",
        "positive_class": "pass",
        "negative_class": "run",
        "feature_columns": FEATURE_COLUMNS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "transformed_feature_names": transformed_feature_names(pipeline),
        "scaler_mean": scaler.mean_.astype(float).tolist(),
        "scaler_scale": scaler.scale_.astype(float).tolist(),
        "onehot_categories": {
            CATEGORICAL_FEATURES[0]: [str(c) for c in encoder.categories_[0]]
        },
        "coefficients": clf.coef_[0].astype(float).tolist(),
        "intercept": float(clf.intercept_[0]),
        "classes": [int(c) for c in clf.classes_],
        "parity_samples": [
            {
                "features": {k: _json_ready(row[k]) for k in FEATURE_COLUMNS},
                "pass_probability": float(prob),
            }
            for (_, row), prob in zip(sample.iterrows(), python_proba)
        ],
        "metrics": metrics_payload,
    }

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    path = path or (DOCS_DIR / "model_data.json")
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    bundle = (
        "window.MODEL_DATA = "
        + json.dumps(payload)
        + ";\nwindow.METRICS = "
        + json.dumps(metrics_payload)
        + ";\n"
    )
    (DOCS_DIR / "model_bundle.js").write_text(bundle, encoding="utf-8")
    (DOCS_DIR / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    return payload


def copy_figures_to_docs() -> None:
    DOCS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for name in (
        "roc_curves.png",
        "confusion_matrix.png",
        "feature_importance.png",
        "pass_prob_heatmap.png",
    ):
        src = FIGURES_DIR / name
        if src.exists():
            shutil.copy2(src, DOCS_FIGURES_DIR / name)
