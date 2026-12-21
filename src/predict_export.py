"""Pure-Python replica of the exported logistic model (matches docs/predict.js)."""

from __future__ import annotations

import math
from typing import Mapping


def _sigmoid(logit: float) -> float:
    if logit >= 0:
        z = math.exp(-logit)
        return 1.0 / (1.0 + z)
    z = math.exp(logit)
    return z / (1.0 + z)


def vectorize_exported(features: Mapping, model: dict) -> list[float]:
    numeric = []
    for i, name in enumerate(model["numeric_features"]):
        raw = float(features[name])
        scale = float(model["scaler_scale"][i]) or 1.0
        numeric.append((raw - float(model["scaler_mean"][i])) / scale)
    cat_name = model["categorical_features"][0]
    categories = model["onehot_categories"][cat_name]
    value = str(features[cat_name]).lower()
    onehot = [1.0 if value == cat else 0.0 for cat in categories]
    return numeric + onehot


def predict_pass_probability(features: Mapping, model: dict) -> float:
    vector = vectorize_exported(features, model)
    logit = float(model["intercept"])
    for coef, value in zip(model["coefficients"], vector):
        logit += float(coef) * float(value)
    return float(_sigmoid(logit))


def explain_prediction(features: Mapping, model: dict, top_n: int = 6) -> dict:
    vector = vectorize_exported(features, model)
    names = model["transformed_feature_names"]
    contribs = []
    for name, coef, value in zip(names, model["coefficients"], vector):
        contribs.append(
            {
                "feature": name,
                "contribution": float(coef) * float(value),
            }
        )
    contribs.sort(key=lambda row: abs(row["contribution"]), reverse=True)
    proba = predict_pass_probability(features, model)
    return {
        "pass_probability": proba,
        "run_probability": 1.0 - proba,
        "predicted_call": "pass" if proba >= 0.5 else "run",
        "top_factors": contribs[:top_n],
    }
