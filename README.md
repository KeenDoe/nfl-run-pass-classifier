# NFL Run vs. Pass Play Classifier

A leakage-free classifier that predicts whether an NFL offense will **run or pass** using only information available **before the snap**. The model is trained on real [nflverse](https://github.com/nflverse/nflverse-data) play-by-play data, evaluated on a held-out future season, and shipped with an interactive static demo.

**Live-style demo:** open [`docs/index.html`](docs/index.html) locally or serve the `docs/` folder (GitHub Pages ready).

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

The interactive demo exports the trained **Logistic Regression** so the browser can reproduce the Python probabilities exactly and show per-play factor contributions.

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

`pytest` covers:

- run/pass filtering (kneels, spikes, two-point tries, aborted plays, non-scrimmage plays)
- pre-snap feature engineering, including a leakage assertion
- probability bounds for all four model families
- parity between the Python export replica, stored sklearn samples, and the JavaScript demo model

## What I Learned / ML Highlights

- **Time-based evaluation matters.** A random split would leak future league tendencies into training. Tuning HistGradientBoosting on 2023→2024 and testing on 2025 keeps the reported scores honest.
- **Leakage is easy in play-by-play data.** Columns like `epa`, `qb_dropback`, and `xpass` look useful and are almost perfectly aligned with the label. The feature list is restricted to pre-snap state, and tests fail if a banned column enters the matrix.
- **A strong baseline is situational, not fancy.** Down, distance, and shotgun already separate a lot of calls. Gradient boosting improves ranking and calibration beyond logistic regression, but the logistic model remains the right export for an explainable browser demo.
- **Calibration metrics belong next to accuracy.** Pass rate is already ~57%, so accuracy alone overstates skill. ROC-AUC, log loss, and Brier score show whether the probabilities are useful, not just the hard calls.
- **Export parity is a real engineering constraint.** The demo is only trustworthy if scaling, one-hot order, and the logistic sigmoid match scikit-learn. The repo stores sklearn sample probabilities and checks the JavaScript scorer against them.

## License / data credit

Play-by-play data courtesy of the [nflverse](https://github.com/nflverse) project. This repository is a portfolio modeling demo, not an official NFL product.
