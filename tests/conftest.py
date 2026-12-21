from __future__ import annotations

import pandas as pd
import pytest


def _base_row(**overrides):
    row = {
        "season": 2024,
        "season_type": "REG",
        "week": 1,
        "game_id": "2024_01_AAA_BBB",
        "play_id": 100,
        "play_type": "pass",
        "down": 1,
        "ydstogo": 10,
        "yardline_100": 75,
        "qtr": 1,
        "half_seconds_remaining": 1600,
        "game_seconds_remaining": 3400,
        "score_differential": 0,
        "posteam_timeouts_remaining": 3,
        "defteam_timeouts_remaining": 3,
        "shotgun": 1,
        "no_huddle": 0,
        "posteam_type": "home",
        "goal_to_go": 0,
        "qb_kneel": 0,
        "qb_spike": 0,
        "two_point_attempt": 0,
        "aborted_play": 0,
        "posteam": "AAA",
        "defteam": "BBB",
        "yards_gained": 12,
        "epa": 0.4,
        "qb_dropback": 1,
        "pass": 1,
        "rush": 0,
    }
    row.update(overrides)
    return row


@pytest.fixture
def raw_plays() -> pd.DataFrame:
    rows = [
        _base_row(play_id=1, play_type="pass"),
        _base_row(play_id=2, play_type="run", shotgun=0, qb_dropback=0),
        _base_row(play_id=3, play_type="qb_kneel", qb_kneel=1),
        _base_row(play_id=4, play_type="qb_spike", qb_spike=1),
        _base_row(play_id=5, play_type="punt"),
        _base_row(play_id=6, play_type="pass", two_point_attempt=1, down=None),
        _base_row(play_id=7, play_type="run", aborted_play=1),
        _base_row(play_id=8, play_type="pass", season_type="PRE"),
        _base_row(play_id=9, play_type="run", down=3, ydstogo=2, yardline_100=8, shotgun=0),
        _base_row(play_id=10, play_type="pass", down=2, yardline_100=None),
        _base_row(play_id=11, play_type="no_play"),
        _base_row(play_id=12, play_type="pass", qtr=4, half_seconds_remaining=90, game_seconds_remaining=90, score_differential=-4),
    ]
    rows[1]["pass"] = 0
    rows[1]["rush"] = 1
    return pd.DataFrame(rows)
