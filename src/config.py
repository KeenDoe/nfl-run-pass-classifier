"""Project-wide constants for data, features, and evaluation."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DOCS_DIR = ROOT / "docs"
DOCS_FIGURES_DIR = DOCS_DIR / "figures"

NFLVERSE_PBP_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/pbp/"
    "play_by_play_{year}.parquet"
)

# Latest three completed seasons as of project build (2026 regular season is in progress).
SEASONS = (2023, 2024, 2025)
TRAIN_SEASONS = (2023, 2024)
TEST_SEASON = 2025
TUNE_TRAIN_SEASON = 2023
TUNE_VAL_SEASON = 2024

RANDOM_STATE = 42
PASS_LABEL = 1
RUN_LABEL = 0
TARGET_COL = "is_pass"

# Strictly pre-snap model inputs. Order is part of the exported web contract.
NUMERIC_FEATURES = [
    "down",
    "ydstogo",
    "yardline_100",
    "qtr",
    "half_seconds_remaining",
    "game_seconds_remaining",
    "score_differential",
    "posteam_timeouts_remaining",
    "defteam_timeouts_remaining",
    "shotgun",
    "no_huddle",
    "goal_to_go",
    "is_red_zone",
    "is_two_minute_warning",
    "score_diff_per_minute",
]
CATEGORICAL_FEATURES = ["posteam_type"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Columns that are only known after the snap (or that encode the outcome / call).
LEAKAGE_COLUMNS = frozenset(
    {
        "play_type",
        "yards_gained",
        "epa",
        "wpa",
        "success",
        "first_down",
        "touchdown",
        "pass_touchdown",
        "rush_touchdown",
        "complete_pass",
        "incomplete_pass",
        "interception",
        "sack",
        "fumble",
        "fumble_lost",
        "air_yards",
        "yards_after_catch",
        "pass_length",
        "pass_location",
        "run_location",
        "run_gap",
        "qb_dropback",
        "qb_scramble",
        "qb_kneel",
        "qb_spike",
        "rush",
        "pass",
        "rush_attempt",
        "pass_attempt",
        "passer",
        "passer_player_name",
        "passer_player_id",
        "rusher",
        "rusher_player_name",
        "rusher_player_id",
        "receiver",
        "receiver_player_name",
        "receiver_player_id",
        "passing_yards",
        "rushing_yards",
        "receiving_yards",
        "cp",
        "cpoe",
        "xpass",
        "pass_oe",
        "xyac_epa",
        "xyac_mean_yardage",
        "series_success",
        "series_result",
        "third_down_converted",
        "third_down_failed",
        "fourth_down_converted",
        "fourth_down_failed",
        "td_team",
        "return_touchdown",
        "safety",
        "tackled_for_loss",
        "qb_hit",
        "penalty",
        "desc",
        "score_differential_post",
        "posteam_score_post",
        "defteam_score_post",
        "home_wp_post",
        "away_wp_post",
        "end_yard_line",
        "end_clock_time",
    }
)

RAW_COLUMNS_NEEDED = [
    "season",
    "season_type",
    "week",
    "game_id",
    "play_id",
    "play_type",
    "down",
    "ydstogo",
    "yardline_100",
    "qtr",
    "half_seconds_remaining",
    "game_seconds_remaining",
    "score_differential",
    "posteam_timeouts_remaining",
    "defteam_timeouts_remaining",
    "shotgun",
    "no_huddle",
    "posteam_type",
    "goal_to_go",
    "qb_kneel",
    "qb_spike",
    "two_point_attempt",
    "aborted_play",
    "posteam",
    "defteam",
]
