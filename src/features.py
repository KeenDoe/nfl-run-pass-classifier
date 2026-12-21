"""Leakage-free pre-snap feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    LEAKAGE_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_COL,
)


def _as_int_flag(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(0).astype(int).clip(0, 1)


def engineer_presnap_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add situational flags that are fully determined before the snap."""
    out = df.copy()
    out["down"] = pd.to_numeric(out["down"], errors="coerce")
    out["ydstogo"] = pd.to_numeric(out["ydstogo"], errors="coerce")
    out["yardline_100"] = pd.to_numeric(out["yardline_100"], errors="coerce")
    out["qtr"] = pd.to_numeric(out["qtr"], errors="coerce")
    out["half_seconds_remaining"] = pd.to_numeric(
        out["half_seconds_remaining"], errors="coerce"
    )
    out["game_seconds_remaining"] = pd.to_numeric(
        out["game_seconds_remaining"], errors="coerce"
    )
    out["score_differential"] = pd.to_numeric(out["score_differential"], errors="coerce")
    out["posteam_timeouts_remaining"] = pd.to_numeric(
        out["posteam_timeouts_remaining"], errors="coerce"
    )
    out["defteam_timeouts_remaining"] = pd.to_numeric(
        out["defteam_timeouts_remaining"], errors="coerce"
    )
    out["shotgun"] = _as_int_flag(out["shotgun"])
    out["no_huddle"] = _as_int_flag(out["no_huddle"])
    out["goal_to_go"] = _as_int_flag(out["goal_to_go"])
    out["posteam_type"] = out["posteam_type"].astype(str).str.lower()

    out["is_red_zone"] = (out["yardline_100"] <= 20).astype(int)
    out["is_two_minute_warning"] = (
        out["qtr"].isin([2, 4]) & (out["half_seconds_remaining"] <= 120)
    ).astype(int)
    minutes_remaining = np.maximum(out["game_seconds_remaining"] / 60.0, 0.5)
    out["score_diff_per_minute"] = out["score_differential"] / minutes_remaining
    return out


def assert_no_leakage(feature_columns: list[str] | None = None) -> None:
    cols = list(feature_columns or FEATURE_COLUMNS)
    leaked = sorted(set(cols) & LEAKAGE_COLUMNS)
    if leaked:
        raise AssertionError(f"Post-snap leakage columns present in features: {leaked}")
    if TARGET_COL in cols:
        raise AssertionError("Target column leaked into the feature matrix")


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return the model matrix with only approved pre-snap columns."""
    assert_no_leakage(FEATURE_COLUMNS)
    featured = engineer_presnap_features(df)
    missing = [c for c in FEATURE_COLUMNS if c not in featured.columns]
    if missing:
        raise ValueError(f"Missing engineered features: {missing}")
    matrix = featured[FEATURE_COLUMNS].copy()
    leaked_in_matrix = sorted(set(matrix.columns) & LEAKAGE_COLUMNS)
    if leaked_in_matrix:
        raise AssertionError(f"Leakage columns entered the model matrix: {leaked_in_matrix}")
    return matrix


def split_by_season(
    df: pd.DataFrame,
    train_seasons: tuple[int, ...],
    test_season: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Strict time-based split: earlier seasons train, latest season tests."""
    if test_season in train_seasons:
        raise ValueError("Test season must not appear in the training seasons")
    if max(train_seasons) >= test_season:
        raise ValueError("Every training season must be strictly earlier than the test season")
    train = df[df["season"].isin(train_seasons)].copy()
    test = df[df["season"] == test_season].copy()
    if train.empty or test.empty:
        raise ValueError("Time-based split produced an empty train or test partition")
    return train.reset_index(drop=True), test.reset_index(drop=True)


def xy_from_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    features = build_feature_frame(df)
    target = df[TARGET_COL].astype(int)
    return features, target


def feature_defaults_from_train(train_df: pd.DataFrame) -> dict:
    """Typical pre-snap state used for partial-dependence style charts."""
    featured = engineer_presnap_features(train_df)
    defaults = {}
    for col in NUMERIC_FEATURES:
        defaults[col] = float(featured[col].median())
    defaults["posteam_type"] = str(featured["posteam_type"].mode().iloc[0])
    defaults["shotgun"] = int(round(defaults["shotgun"]))
    defaults["no_huddle"] = int(round(defaults["no_huddle"]))
    defaults["goal_to_go"] = 0
    defaults["is_red_zone"] = 0
    defaults["is_two_minute_warning"] = 0
    return defaults
