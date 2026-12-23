# NFL Run vs. Pass Play Classifier

A leakage-free classifier that predicts whether an NFL offense will **run or pass** using only information available **before the snap**. The model is trained on real [nflverse](https://github.com/nflverse/nflverse-data) play-by-play data, evaluated on a held-out future season, and shipped with an interactive static demo.

**Live demo:** [keendoe.github.io/projects/nfl-run-pass/](https://keendoe.github.io/projects/nfl-run-pass/) · **Portfolio:** [keendoe.github.io](https://keendoe.github.io/)

You can also open [`docs/index.html`](docs/index.html) locally or serve the `docs/` folder (GitHub Pages ready).

## Held-out results (2025 season)

Models were trained on **2023 + 2024** and scored once on **2025**. No random split across seasons.

| Model | Accuracy | ROC-AUC | Log Loss | Brier Score |
| --- | ---: | ---: | ---: | ---: |
| Majority baseline (`DummyClassifier`, prior) | 0.5707 | 0.5000 | 0.6832 | 0.2451 |
| Logistic Regression | 0.7141 | 0.7640 | 0.5779 | 0.1951 |
| Random Forest | 0.7238 | 0.7922 | 0.5446 | 0.1831 |
| **HistGradientBoosting** (tuned) | **0.7257** | **0.7953** | **0.5411** | **0.1819** |

- Train plays: **70,166** (2023: 35,378 + 2024: 34,788)
- Test plays: **34,413** (2025)
- Test pass rate: **57.07%**
- Best model: HistGradientBoosting (`learning_rate=0.05`, `max_depth=7`, `min_samples_leaf=80`, `l2_regularization=0.1`)
- Exact scores, confusion matrices, and filtering counts: [`reports/metrics.json`](reports/metrics.json)

The best model, tuned HistGradientBoosting, reaches a held-out **ROC-AUC of 0.7953** on the 2025 season, compared with 0.5000 for the majority baseline.

The interactive demo exports the trained **Logistic Regression** so the browser can reproduce the Python probabilities exactly and show per-play factor contributions.

### Baseline

The baseline is a **majority-class classifier** (`sklearn.dummy.DummyClassifier(strategy="prior")` in [`src/models.py`](src/models.py)). It ignores every pre-snap feature:

- **What it predicts:** it always predicts the most common class in the training data, which is **pass** (57.77% of 2023–2024 training plays).
- **Its probability:** for every play it outputs the training pass rate, so it never ranks one play as more likely to be a pass than another.
- **Held-out 2025 scores:** accuracy **0.5707**, which is exactly the 2025 test pass rate (19,639 of 34,413 plays were passes); ROC-AUC **0.5000** (no ranking skill); log loss **0.6832**; Brier score **0.2451**. Its confusion matrix shows 0 runs predicted correctly and all 14,774 runs called as passes.

Any real model has to beat 0.5707 accuracy and 0.5000 ROC-AUC to show that the pre-snap situation carries information. The best model improves on the baseline by **+15.5 accuracy points** (0.7257) and **+0.2953 ROC-AUC** (0.7953).

### Season split

The split is strictly **time-based** ([`split_by_season`](src/features.py)), not random:

| Partition | Seasons | Plays | Passes | Runs | Pass rate |
| --- | --- | ---: | ---: | ---: | ---: |
| Train | 2023 + 2024 | 70,166 | 40,538 | 29,628 | 57.77% |
| Test (held out) | 2025 | 34,413 | 19,639 | 14,774 | 57.07% |

- Hyperparameters for HistGradientBoosting were tuned inside the training period only: fit on **2023**, validate on **2024** (36 trials, best validation ROC-AUC 0.7869). The 2025 test season was scored once, after tuning.
- `split_by_season` raises an error if the test season appears in the training seasons or if any training season is not strictly earlier than the test season.

**Why this prevents future leakage:** a random split would put 2025 plays in the training set, so the model could learn 2025 league tendencies (rule changes, scheme trends, shifts in pass rate) before being "tested" on them. Training only on earlier seasons and testing only on the later season mirrors how the model would actually be used: predicting a season it has never seen.

### Charts

![ROC curves](reports/figures/roc_curves.png)

![Confusion matrix](reports/figures/confusion_matrix.png)

![Feature importance](reports/figures/feature_importance.png)

![Pass probability heatmap](reports/figures/pass_prob_heatmap.png)

Shotgun, down, and yards-to-go dominate the permutation importance ranking. The heatmap holds other pre-snap fields at training-set medians (shotgun, home possession, midfield-ish field position, tied score) and varies only down and distance.

## Data

Play-by-play files are downloaded from nflverse GitHub releases:

```text
https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_<YEAR>.parquet
```

As of this build, **2023, 2024, and 2025** are the latest three completed seasons (regular season + playoffs). The 2026 file exists but the season is still in progress, so it is excluded.

Raw parquet files are cached under `data/raw/` and are **gitignored**.

### Filtering criteria

Starting from 147,928 raw rows across the three seasons:

1. Keep `season_type` in `{REG, POST}`.
2. Keep `play_type` in `{run, pass}`. Kneels and spikes already use `qb_kneel` / `qb_spike` play types in nflverse and drop out here.
3. Explicitly drop `qb_kneel == 1` and `qb_spike == 1`.
4. Drop two-point conversion attempts.
5. Drop aborted plays.
6. Require non-null down, distance, yard line, clock, score, timeouts, and possession team.
7. Keep downs 1–4, `ydstogo >= 1`, and `yardline_100` in 1–99.

That leaves **104,579** standard scrimmage plays (60,177 pass / 44,402 run). QB scrambles stay labeled as runs because that is how nflverse records `play_type`.

## Features (strictly pre-snap)

The model never sees post-snap fields such as `yards_gained`, `epa`, `qb_dropback`, `pass`, `rush`, air yards, or player names.

| Feature | Meaning |
| --- | --- |
| `down`, `ydstogo`, `yardline_100` | Down, distance, yards from the opponent end zone |
| `qtr`, `half_seconds_remaining`, `game_seconds_remaining` | Clock state |
| `score_differential` | Offense score minus defense score |
| `posteam_timeouts_remaining`, `defteam_timeouts_remaining` | Timeouts left |
| `shotgun`, `no_huddle` | Formation / tempo |
| `posteam_type` | Home or away possession |
| `goal_to_go` | Distance equals yards to the end zone |
| `is_red_zone` | `yardline_100 <= 20` |
| `is_two_minute_warning` | Q2 or Q4 with 2:00 or less left in the half |
| `score_diff_per_minute` | Score differential divided by minutes remaining (floor 0.5) |

### How post-snap information was excluded

Every model input is known **before the ball is snapped**. The exclusion works in three layers:

1. **Allow-list of features.** The model matrix is built only from the 16 columns in `FEATURE_COLUMNS` ([`src/config.py`](src/config.py)): the pre-snap columns above plus `is_red_zone`, `is_two_minute_warning`, and `score_diff_per_minute`, which are computed in [`src/features.py`](src/features.py) from yard line, down/quarter/clock, and score/clock only. `build_feature_frame` selects exactly these columns, so anything else in the raw data is dropped.
2. **Deny-list of leakage columns.** `LEAKAGE_COLUMNS` lists fields that are only known after the snap or that encode the call or its outcome. `assert_no_leakage` raises an error if any of them (or the target `is_pass`) appears in the feature list, and `build_feature_frame` checks the built matrix again. The test `test_leakage_guard_raises_when_banned_column_is_added` confirms the guard fires.
3. **Filtering uses post-snap columns only to choose rows, never as inputs.** `play_type`, `qb_kneel`, `qb_spike`, `two_point_attempt`, and `aborted_play` decide which plays are kept and define the label, but none of them is passed to the model.

Post-snap and outcome columns explicitly excluded by `LEAKAGE_COLUMNS`:

| Group | Excluded columns |
| --- | --- |
| The call itself / label | `play_type`, `pass`, `rush`, `pass_attempt`, `rush_attempt`, `qb_dropback`, `qb_scramble`, `qb_kneel`, `qb_spike` |
| Play result | `yards_gained`, `epa`, `wpa`, `success`, `first_down`, `touchdown`, `pass_touchdown`, `rush_touchdown`, `return_touchdown`, `td_team`, `safety`, `tackled_for_loss`, `qb_hit` |
| Passing / rushing outcome | `complete_pass`, `incomplete_pass`, `interception`, `sack`, `fumble`, `fumble_lost`, `air_yards`, `yards_after_catch`, `pass_length`, `pass_location`, `run_location`, `run_gap`, `passing_yards`, `rushing_yards`, `receiving_yards` |
| Players involved | `passer`, `passer_player_name`, `passer_player_id`, `rusher`, `rusher_player_name`, `rusher_player_id`, `receiver`, `receiver_player_name`, `receiver_player_id` |
| nflverse model outputs computed from the play | `cp`, `cpoe`, `xpass`, `pass_oe`, `xyac_epa`, `xyac_mean_yardage` |
| Series / down outcome | `series_success`, `series_result`, `third_down_converted`, `third_down_failed`, `fourth_down_converted`, `fourth_down_failed` |
| State after the play | `score_differential_post`, `posteam_score_post`, `defteam_score_post`, `home_wp_post`, `away_wp_post`, `end_yard_line`, `end_clock_time`, `penalty`, `desc` |

Columns like `qb_dropback`, `epa`, and `xpass` look useful but are almost perfectly tied to what happened on the play, so including them would make the model look far better than it really is.

## One play the model got wrong

From the held-out 2025 test set, scored with the retrained best model (HistGradientBoosting). This is one of the **9,441** test plays it misclassified out of 34,413.

| Pre-snap detail | Value |
| --- | --- |
| Game | 2025 Week 1, Baltimore Ravens at **Buffalo Bills** (`game_id` `2025_01_BAL_BUF`, `play_id` 4472) |
| Possession | Buffalo (home) |
| Quarter / clock | Q4, 1:00 left (60 seconds left in the game) |
| Down and distance | 1st and 10 |
| Field position | Buffalo 34-yard line (`yardline_100` = 66) |
| Score | Buffalo trailing by 2 (`score_differential` = −2) |
| Timeouts | Buffalo 0, Baltimore 3 |
| Formation / tempo | Shotgun, no-huddle |

- **Model prediction:** **Pass**, with a pass probability of **0.9554** (95.5%).
- **What actually happened:** **Run**. Play description: *"(1:00) (No Huddle, Shotgun) 17-J.Allen scrambles right end pushed ob at BUF 39 for 5 yards."*
- **Why it missed:** Trailing by 2 with a minute left, no timeouts, and a shotgun no-huddle look is a textbook passing situation, so the model was very confident in a pass. Josh Allen dropped back but scrambled, and nflverse labels QB scrambles as runs, so the play counts as a run even though it started as a pass play. The model only sees the situation before the snap and has no information about the players or what happens after it, so it cannot anticipate a scramble. Scrambles account for 851 of the 9,441 held-out errors.

## Project structure

```text
.
├── data/                      # local cache (gitignored raw/processed files)
├── docs/                      # static GitHub Pages demo
│   ├── index.html
│   ├── model_data.json        # exported logistic regression
│   ├── model_bundle.js        # same model inlined for file:// use
│   └── figures/
├── reports/
│   ├── metrics.json
│   ├── filtering_summary.json
│   └── figures/
├── src/
│   ├── data.py                # download + filter
│   ├── features.py            # pre-snap features + time split
│   ├── models.py              # sklearn pipelines + HGB tuning
│   ├── train.py               # end-to-end pipeline
│   ├── plots.py
│   └── export.py
├── tests/
├── requirements.txt
└── README.md
```

## Setup and run (Windows-friendly)

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m src.train
python -m pytest
python -m http.server 8000 --directory docs
```

Then open [http://localhost:8000](http://localhost:8000).

macOS / Linux activation is `source .venv/bin/activate`. Training downloads the three parquet files on first run and reuses the local cache afterwards.

## Tests

The test suite has **11 tests**. Run it from the repository root after installing the requirements:

**Windows (Command Prompt / PowerShell):**

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m src.train
python -m pytest -v
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.train
python -m pytest -v
```

`python -m src.train` should be run once before the tests, because the export-parity and metrics tests read the trained artifacts in `docs/` and `reports/` that training writes. A successful run ends with `11 passed`. Node.js is optional; the JavaScript parity test is skipped if `node` is not installed.

`pytest` covers:

- run/pass filtering (kneels, spikes, two-point tries, aborted plays, non-scrimmage plays): `tests/test_filtering.py`, 2 tests
- pre-snap feature engineering, including a leakage assertion and the season split: `tests/test_features.py`, 4 tests
- probability bounds for all four model families: `tests/test_predictions.py`, 1 test
- parity between the Python export replica, stored sklearn samples, and the JavaScript demo model, plus a check of the held-out scores in `reports/metrics.json`: `tests/test_export_parity.py`, 4 tests

## What I Learned / ML Highlights

- **Time-based evaluation matters.** A random split would leak future league tendencies into training. Tuning HistGradientBoosting on 2023→2024 and testing on 2025 keeps the reported scores honest.
- **Leakage is easy in play-by-play data.** Columns like `epa`, `qb_dropback`, and `xpass` look useful and are almost perfectly aligned with the label. The feature list is restricted to pre-snap state, and tests fail if a banned column enters the matrix.
- **A strong baseline is situational, not fancy.** Down, distance, and shotgun already separate a lot of calls. Gradient boosting improves ranking and calibration beyond logistic regression, but the logistic model remains the right export for an explainable browser demo.
- **Calibration metrics belong next to accuracy.** Pass rate is already ~57%, so accuracy alone overstates skill. ROC-AUC, log loss, and Brier score show whether the probabilities are useful, not just the hard calls.
- **Export parity is a real engineering constraint.** The demo is only trustworthy if scaling, one-hot order, and the logistic sigmoid match scikit-learn. The repo stores sklearn sample probabilities and checks the JavaScript scorer against them.

## License / data credit

Play-by-play data courtesy of the [nflverse](https://github.com/nflverse) project. This repository is a portfolio modeling demo, not an official NFL product.
