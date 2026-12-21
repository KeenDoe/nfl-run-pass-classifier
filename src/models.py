"""Scikit-learn pipelines and time-aware hyperparameter search."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, RANDOM_STATE


def make_preprocessor(*, scale_numeric: bool) -> ColumnTransformer:
    numeric_step: Any = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        transformers=[
            ("num", numeric_step, NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_dummy() -> Pipeline:
    return Pipeline(
        steps=[
            ("prep", make_preprocessor(scale_numeric=False)),
            ("clf", DummyClassifier(strategy="prior", random_state=RANDOM_STATE)),
        ]
    )


def make_logreg(C: float = 1.0) -> Pipeline:
    return Pipeline(
        steps=[
            ("prep", make_preprocessor(scale_numeric=True)),
            (
                "clf",
                LogisticRegression(
                    C=C,
                    max_iter=2000,
                    solver="lbfgs",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def make_random_forest(
    n_estimators: int = 400,
    max_depth: int | None = 14,
    min_samples_leaf: int = 4,
) -> Pipeline:
    return Pipeline(
        steps=[
            ("prep", make_preprocessor(scale_numeric=False)),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def make_hist_gb(
    learning_rate: float = 0.08,
    max_depth: int | None = 5,
    max_leaf_nodes: int = 31,
    min_samples_leaf: int = 40,
    l2_regularization: float = 0.0,
    max_iter: int = 220,
) -> Pipeline:
    return Pipeline(
        steps=[
            ("prep", make_preprocessor(scale_numeric=False)),
            (
                "clf",
                HistGradientBoostingClassifier(
                    learning_rate=learning_rate,
                    max_depth=max_depth,
                    max_leaf_nodes=max_leaf_nodes,
                    min_samples_leaf=min_samples_leaf,
                    l2_regularization=l2_regularization,
                    max_iter=max_iter,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


HGB_GRID = [
    {
        "learning_rate": lr,
        "max_depth": depth,
        "max_leaf_nodes": 31,
        "min_samples_leaf": leaf,
        "l2_regularization": l2,
        "max_iter": 220,
    }
    for lr in (0.05, 0.08, 0.12)
    for depth in (3, 5, 7)
    for leaf in (30, 80)
    for l2 in (0.0, 0.1)
]


def tune_hist_gb(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> tuple[dict, list[dict]]:
    """Select HGB hyperparameters on a later validation season, never the test season."""
    trials: list[dict] = []
    best_params: dict | None = None
    best_auc = -np.inf
    best_logloss = np.inf

    for params in HGB_GRID:
        model = make_hist_gb(**params)
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_val)[:, 1]
        auc = float(roc_auc_score(y_val, proba))
        ll = float(log_loss(y_val, proba, labels=[0, 1]))
        trial = {**params, "val_roc_auc": auc, "val_log_loss": ll}
        trials.append(trial)
        better_auc = auc > best_auc + 1e-12
        tied_auc_better_ll = abs(auc - best_auc) <= 1e-12 and ll < best_logloss
        if better_auc or tied_auc_better_ll:
            best_auc = auc
            best_logloss = ll
            best_params = params

    if best_params is None:
        raise RuntimeError("HistGradientBoosting tuning produced no candidates")
    return best_params, trials


def transformed_feature_names(pipeline: Pipeline) -> list[str]:
    prep: ColumnTransformer = pipeline.named_steps["prep"]
    return list(prep.get_feature_names_out())
