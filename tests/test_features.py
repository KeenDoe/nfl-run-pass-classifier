import pandas as pd
import pytest

from src.config import FEATURE_COLUMNS, LEAKAGE_COLUMNS, TARGET_COL
from src.data import filter_run_pass_plays
from src.features import (
    assert_no_leakage,
    build_feature_frame,
    engineer_presnap_features,
    split_by_season,
)


def test_engineered_flags_are_presnap(raw_plays):
    filtered, _ = filter_run_pass_plays(raw_plays)
    featured = engineer_presnap_features(filtered)

    red_zone = featured.loc[featured["play_id"] == 9].iloc[0]
    assert red_zone["is_red_zone"] == 1
    assert red_zone["goal_to_go"] == 0

    two_min = featured.loc[featured["play_id"] == 12].iloc[0]
    assert two_min["is_two_minute_warning"] == 1
    assert two_min["score_diff_per_minute"] == pytest.approx(-4 / 1.5)


def test_feature_matrix_excludes_post_snap_leakage(raw_plays):
    filtered, _ = filter_run_pass_plays(raw_plays)
    matrix = build_feature_frame(filtered)

    assert list(matrix.columns) == FEATURE_COLUMNS
    assert TARGET_COL not in matrix.columns
    leaked = set(matrix.columns) & LEAKAGE_COLUMNS
    assert leaked == set()
    for banned in ("yards_gained", "epa", "play_type", "qb_dropback", "pass", "rush", "xpass"):
        assert banned not in matrix.columns
    assert_no_leakage(list(matrix.columns))


def test_leakage_guard_raises_when_banned_column_is_added():
    with pytest.raises(AssertionError, match="leakage"):
        assert_no_leakage(FEATURE_COLUMNS + ["epa"])


def test_time_based_split_never_mixes_seasons():
    df = pd.DataFrame(
        {
            "season": [2023, 2023, 2024, 2024, 2025, 2025],
            "is_pass": [1, 0, 1, 0, 1, 0],
        }
    )
    train, test = split_by_season(df, (2023, 2024), 2025)
    assert set(train["season"]) == {2023, 2024}
    assert set(test["season"]) == {2025}
    assert train["season"].max() < test["season"].min()
