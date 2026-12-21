"""Download, cache, and filter nflverse play-by-play data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable
from urllib.request import urlretrieve

import pandas as pd

from src.config import (
    NFLVERSE_PBP_URL,
    PROCESSED_DIR,
    RAW_COLUMNS_NEEDED,
    RAW_DIR,
    REPORTS_DIR,
    SEASONS,
    TARGET_COL,
)


def raw_path(season: int) -> Path:
    return RAW_DIR / f"play_by_play_{season}.parquet"


def download_season(season: int, force: bool = False) -> Path:
    """Download one season of nflverse PBP parquet into the local cache."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    dest = raw_path(season)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return dest
    url = NFLVERSE_PBP_URL.format(year=season)
    tmp = dest.with_suffix(".parquet.part")
    urlretrieve(url, tmp)
    tmp.replace(dest)
    return dest


def download_seasons(seasons: Iterable[int] = SEASONS, force: bool = False) -> list[Path]:
    return [download_season(int(season), force=force) for season in seasons]


def load_raw_season(season: int) -> pd.DataFrame:
    path = download_season(season)
    df = pd.read_parquet(path)
    missing = [c for c in RAW_COLUMNS_NEEDED if c not in df.columns]
    if missing:
        raise ValueError(f"Season {season} is missing required columns: {missing}")
    return df


def load_raw_seasons(seasons: Iterable[int] = SEASONS) -> pd.DataFrame:
    frames = [load_raw_season(int(season)) for season in seasons]
    return pd.concat(frames, ignore_index=True)


def _flag(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(0).astype(int)


def filter_run_pass_plays(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Keep standard scrimmage run/pass plays and record row counts at each step.

    Filtering criteria
    ------------------
    1. Regular season and postseason only (`season_type` in {REG, POST}).
    2. `play_type` in {run, pass}. Kneels and spikes already carry their own
       play_type values in nflverse (`qb_kneel`, `qb_spike`) and drop out here.
    3. Explicit guards: drop `qb_kneel == 1` and `qb_spike == 1`.
    4. Drop two-point conversion attempts (`two_point_attempt == 1`).
    5. Drop aborted / broken plays (`aborted_play == 1`).
    6. Require a real down (1-4) and non-null posteam, yard line, distance,
       clock, score, and timeout fields.
    7. Require `ydstogo >= 1` and `yardline_100` in 1..99.

    QB scrambles remain labeled as `play_type == "run"` because that is how
    nflverse records the play result. The model therefore predicts the recorded
    run vs. pass outcome, not the pre-snap play-call intent.
    """
    summary: dict = {"input_rows": int(len(df))}
    work = df.copy()

    if "season_type" in work.columns:
        work = work[work["season_type"].isin(["REG", "POST"])]
    summary["after_season_type"] = int(len(work))

    work = work[work["play_type"].isin(["run", "pass"])]
    summary["after_play_type_run_pass"] = int(len(work))

    kneel = _flag(work["qb_kneel"]) == 1 if "qb_kneel" in work.columns else False
    spike = _flag(work["qb_spike"]) == 1 if "qb_spike" in work.columns else False
    work = work[~(kneel | spike)]
    summary["after_drop_kneel_spike"] = int(len(work))

    if "two_point_attempt" in work.columns:
        work = work[_flag(work["two_point_attempt"]) != 1]
    summary["after_drop_two_point"] = int(len(work))

    if "aborted_play" in work.columns:
        work = work[_flag(work["aborted_play"]) != 1]
    summary["after_drop_aborted"] = int(len(work))

    required = [
        "down",
        "ydstogo",
        "yardline_100",
        "qtr",
        "half_seconds_remaining",
        "game_seconds_remaining",
        "score_differential",
        "posteam_timeouts_remaining",
        "defteam_timeouts_remaining",
        "posteam",
        "posteam_type",
        "shotgun",
        "no_huddle",
        "goal_to_go",
    ]
    work = work.dropna(subset=[c for c in required if c in work.columns])
    summary["after_drop_null_presnap"] = int(len(work))

    work = work[work["down"].isin([1, 2, 3, 4])]
    work = work[work["ydstogo"] >= 1]
    work = work[work["yardline_100"].between(1, 99)]
    work = work[work["posteam_type"].isin(["home", "away"])]
    summary["after_valid_scrimmage_state"] = int(len(work))

    work = work.copy()
    work[TARGET_COL] = (work["play_type"] == "pass").astype(int)
    summary["final_rows"] = int(len(work))
    summary["pass_plays"] = int(work[TARGET_COL].sum())
    summary["run_plays"] = int((work[TARGET_COL] == 0).sum())
    summary["pass_rate"] = float(work[TARGET_COL].mean()) if len(work) else 0.0
    if "season" in work.columns:
        by_season = (
            work.groupby("season")[TARGET_COL]
            .agg(plays="count", pass_plays="sum")
            .reset_index()
        )
        by_season["run_plays"] = by_season["plays"] - by_season["pass_plays"]
        by_season["pass_rate"] = by_season["pass_plays"] / by_season["plays"]
        summary["by_season"] = by_season.to_dict(orient="records")
    return work.reset_index(drop=True), summary


def build_filtered_dataset(
    seasons: Iterable[int] = SEASONS,
    persist: bool = True,
) -> tuple[pd.DataFrame, dict]:
    download_seasons(seasons)
    raw = load_raw_seasons(seasons)
    filtered, summary = filter_run_pass_plays(raw)
    summary["seasons"] = [int(s) for s in seasons]
    summary["raw_rows_by_season"] = {
        str(int(season)): int((raw["season"] == season).sum()) for season in seasons
    }
    if persist:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        filtered.to_parquet(PROCESSED_DIR / "run_pass_plays.parquet", index=False)
        (REPORTS_DIR / "filtering_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
    return filtered, summary
