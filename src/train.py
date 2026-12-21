"""End-to-end training, evaluation, charting, and web export."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import pandas as pd

from src.config import (
    FEATURE_COLUMNS,
    FIGURES_DIR,
    MODELS_DIR,
    REPORTS_DIR,
    SEASONS,
    TARGET_COL,
    TEST_SEASON,
    TRAIN_SEASONS,
    TUNE_TRAIN_SEASON,
    TUNE_VAL_SEASON,
)
from src.data import build_filtered_dataset
from src.evaluate import evaluate_classifier, public_metrics
from src.export import copy_figures_to_docs, export_logistic_model
from src.features import (
    assert_no_leakage,
    build_feature_frame,
    feature_defaults_from_train,
    split_by_season,
    xy_from_frame,
)
from src.models import (
    make_dummy,
    make_hist_gb,
    make_logreg,
    make_random_forest,
    tune_hist_gb,
)
from src.plots import (
    MODEL_LABELS,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_pass_prob_heatmap,
    plot_roc_curves,
)


def _fit_and_score(name, model, X_train, y_train, X_test, y_test) -> tuple[object, dict, dict]:
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    metrics = evaluate_classifier(y_test, proba)
    public = public_metrics(metrics)
    public["model"] = name
    return model, metrics, public


def main() -> dict:
    assert_no_leakage(FEATURE_COLUMNS)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    plays, filtering = build_filtered_dataset(SEASONS, persist=True)
    train_df, test_df = split_by_season(plays, TRAIN_SEASONS, TEST_SEASON)
    X_train, y_train = xy_from_frame(train_df)
    X_test, y_test = xy_from_frame(test_df)

    tune_train = plays[plays["season"] == TUNE_TRAIN_SEASON]
    tune_val = plays[plays["season"] == TUNE_VAL_SEASON]
    X_tune, y_tune = xy_from_frame(tune_train)
    X_val, y_val = xy_from_frame(tune_val)
    best_hgb_params, hgb_trials = tune_hist_gb(X_tune, y_tune, X_val, y_val)

    candidates = {
        "majority_baseline": make_dummy(),
        "logistic_regression": make_logreg(),
        "random_forest": make_random_forest(),
        "hist_gradient_boosting": make_hist_gb(**best_hgb_params),
    }

    fitted = {}
    full_metrics = {}
    public = {}
    roc_payload = {}
    for name, model in candidates.items():
        fitted_model, metrics, pub = _fit_and_score(
            name, model, X_train, y_train, X_test, y_test
        )
        fitted[name] = fitted_model
        full_metrics[name] = metrics
        public[name] = pub
        roc_payload[name] = {
            "fpr": metrics["roc_curve"]["fpr"],
            "tpr": metrics["roc_curve"]["tpr"],
            "roc_auc": metrics["roc_auc"],
        }
        joblib.dump(fitted_model, MODELS_DIR / f"{name}.joblib")

    best_name = max(
        public,
        key=lambda n: (public[n]["roc_auc"], -public[n]["log_loss"]),
    )
    best_model = fitted[best_name]

    plot_roc_curves(roc_payload)
    plot_confusion_matrix(
        public[best_name]["confusion_matrix"]["matrix"],
        MODEL_LABELS[best_name],
    )
    _, importance_rows = plot_feature_importance(best_model, X_test, y_test)
    defaults = feature_defaults_from_train(train_df)
    plot_pass_prob_heatmap(best_model, defaults)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_source": "nflverse play-by-play parquet releases",
        "seasons": list(SEASONS),
        "train_seasons": list(TRAIN_SEASONS),
        "test_season": TEST_SEASON,
        "split": "time_based_train_earlier_test_latest",
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "train_pass_rate": float(train_df[TARGET_COL].mean()),
        "test_pass_rate": float(test_df[TARGET_COL].mean()),
        "filtering": filtering,
        "features": FEATURE_COLUMNS,
        "hgb_tuning": {
            "tune_train_season": TUNE_TRAIN_SEASON,
            "tune_val_season": TUNE_VAL_SEASON,
            "best_params": best_hgb_params,
            "n_trials": len(hgb_trials),
            "best_val_roc_auc": max(t["val_roc_auc"] for t in hgb_trials),
        },
        "models": public,
        "best_model": best_name,
        "best_model_label": MODEL_LABELS[best_name],
        "feature_importance": importance_rows,
        "heatmap_defaults": defaults,
        "notes": {
            "label": "is_pass = 1 when play_type == 'pass'",
            "scrambles": "QB scrambles are labeled as runs, matching nflverse play_type",
            "demo_model": "logistic_regression",
        },
    }
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (REPORTS_DIR / "hgb_tuning_trials.json").write_text(
        json.dumps(hgb_trials, indent=2), encoding="utf-8"
    )

    export_logistic_model(
        fitted["logistic_regression"],
        payload,
        build_feature_frame(test_df),
    )
    copy_figures_to_docs()
    print(json.dumps({k: public[k] for k in public}, indent=2))
    print(f"Best model: {best_name}")
    print(f"Train plays: {len(train_df)}  Test plays: {len(test_df)}")
    return payload


if __name__ == "__main__":
    main()
