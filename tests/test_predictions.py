import numpy as np
import pandas as pd

from src.config import FEATURE_COLUMNS
from src.models import make_dummy, make_hist_gb, make_logreg, make_random_forest


def _toy_xy(n: int = 80):
    rng = np.random.default_rng(42)
    frame = pd.DataFrame(
        {
            "down": rng.integers(1, 5, n),
            "ydstogo": rng.integers(1, 16, n),
            "yardline_100": rng.integers(1, 99, n),
            "qtr": rng.integers(1, 5, n),
            "half_seconds_remaining": rng.integers(0, 1800, n),
            "game_seconds_remaining": rng.integers(0, 3600, n),
            "score_differential": rng.integers(-21, 22, n),
            "posteam_timeouts_remaining": rng.integers(0, 4, n),
            "defteam_timeouts_remaining": rng.integers(0, 4, n),
            "shotgun": rng.integers(0, 2, n),
            "no_huddle": rng.integers(0, 2, n),
            "goal_to_go": rng.integers(0, 2, n),
            "is_red_zone": rng.integers(0, 2, n),
            "is_two_minute_warning": rng.integers(0, 2, n),
            "score_diff_per_minute": rng.normal(0, 2, n),
            "posteam_type": rng.choice(["home", "away"], n),
        }
    )
    # Pass more often on 3rd-and-long and in shotgun, so models have signal.
    logits = (
        0.4 * (frame["down"] >= 3)
        + 0.08 * frame["ydstogo"]
        + 0.7 * frame["shotgun"]
        - 0.03 * frame["score_differential"]
    )
    y = (logits + rng.normal(0, 0.4, n) > 0.8).astype(int)
    return frame[FEATURE_COLUMNS], y


def test_all_models_emit_bounded_pass_probabilities():
    X, y = _toy_xy()
    models = [
        make_dummy(),
        make_logreg(),
        make_random_forest(n_estimators=40, max_depth=6, min_samples_leaf=2),
        make_hist_gb(max_iter=40, min_samples_leaf=5),
    ]
    for model in models:
        model.fit(X, y)
        proba = model.predict_proba(X)[:, 1]
        assert proba.shape == (len(X),)
        assert np.all(proba >= 0.0)
        assert np.all(proba <= 1.0)
        preds = model.predict(X)
        assert set(np.unique(preds)).issubset({0, 1})
