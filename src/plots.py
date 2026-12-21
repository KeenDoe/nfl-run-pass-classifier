"""Dark-themed high-DPI evaluation charts."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.config import FEATURE_COLUMNS, FIGURES_DIR, RANDOM_STATE

BG = "#070b14"
PANEL = "#0e1624"
GRID = "#243044"
TEXT = "#e8f1ff"
MUTED = "#93a4bd"
CYAN = "#22d3ee"
MAGENTA = "#f472b6"
AMBER = "#fbbf24"
LIME = "#a3e635"
VIOLET = "#a78bfa"

MODEL_COLORS = {
    "majority_baseline": MUTED,
    "logistic_regression": CYAN,
    "random_forest": AMBER,
    "hist_gradient_boosting": MAGENTA,
}

MODEL_LABELS = {
    "majority_baseline": "Majority baseline",
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "hist_gradient_boosting": "HistGradientBoosting",
}


def contrast_text_color(rgba) -> str:
    """Pick dark or light label text from the cell background luminance."""
    red, green, blue = rgba[:3]
    luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
    return "#101826" if luminance >= 0.62 else "#f8fbff"


def apply_dark_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": PANEL,
            "savefig.facecolor": BG,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT,
            "axes.titlecolor": TEXT,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": TEXT,
            "grid.color": GRID,
            "grid.alpha": 0.55,
            "font.size": 11,
            "axes.titlesize": 14,
            "axes.titleweight": "bold",
            "figure.dpi": 120,
            "savefig.dpi": 200,
        }
    )


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_roc_curves(curves: dict[str, dict], path: Path | None = None) -> Path:
    apply_dark_style()
    path = path or (FIGURES_DIR / "roc_curves.png")
    fig, ax = plt.subplots(figsize=(8.2, 6.4))
    ax.plot([0, 1], [0, 1], linestyle="--", color=GRID, linewidth=1.2, label="Chance")
    for name, payload in curves.items():
        ax.plot(
            payload["fpr"],
            payload["tpr"],
            color=MODEL_COLORS.get(name, CYAN),
            linewidth=2.2,
            label=f"{MODEL_LABELS.get(name, name)}  AUC={payload['roc_auc']:.3f}",
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves · held-out test season")
    ax.grid(True, linestyle=":")
    legend = ax.legend(frameon=False, loc="lower right")
    for text in legend.get_texts():
        text.set_color(TEXT)
    return _save(fig, path)


def plot_confusion_matrix(cm: list[list[int]], model_label: str, path: Path | None = None) -> Path:
    apply_dark_style()
    path = path or (FIGURES_DIR / "confusion_matrix.png")
    matrix = np.asarray(cm, dtype=int)
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    image = ax.imshow(matrix, cmap="magma")
    ax.set_xticks([0, 1], labels=["Predicted run", "Predicted pass"])
    ax.set_yticks([0, 1], labels=["Actual run", "Actual pass"])
    total = matrix.sum()
    for i in range(2):
        for j in range(2):
            value = matrix[i, j]
            pct = 100.0 * value / total if total else 0.0
            ax.text(
                j,
                i,
                f"{value:,}\n{pct:.1f}%",
                ha="center",
                va="center",
                color=contrast_text_color(image.cmap(image.norm(value))),
                fontsize=13,
                fontweight="bold",
            )
    ax.set_title(f"Confusion matrix · {model_label}")
    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color=MUTED)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=MUTED)
    return _save(fig, path)


def plot_feature_importance(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    path: Path | None = None,
    top_n: int = 12,
) -> tuple[Path, list[dict]]:
    apply_dark_style()
    path = path or (FIGURES_DIR / "feature_importance.png")
    result = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=8,
        random_state=RANDOM_STATE,
        scoring="roc_auc",
        n_jobs=-1,
    )
    order = np.argsort(result.importances_mean)[::-1]
    rows = []
    for idx in order:
        rows.append(
            {
                "feature": FEATURE_COLUMNS[idx],
                "importance_mean": float(result.importances_mean[idx]),
                "importance_std": float(result.importances_std[idx]),
            }
        )
    top = rows[:top_n][::-1]
    fig, ax = plt.subplots(figsize=(8.4, 6.4))
    ax.barh(
        [r["feature"] for r in top],
        [r["importance_mean"] for r in top],
        xerr=[r["importance_std"] for r in top],
        color=CYAN,
        ecolor=VIOLET,
        alpha=0.92,
    )
    ax.set_xlabel("Permutation importance (ROC-AUC drop)")
    ax.set_title("Top pre-snap features · held-out season")
    ax.grid(True, axis="x", linestyle=":")
    return _save(fig, path), rows


def plot_pass_prob_heatmap(
    model,
    defaults: dict,
    path: Path | None = None,
) -> Path:
    apply_dark_style()
    path = path or (FIGURES_DIR / "pass_prob_heatmap.png")
    downs = [1, 2, 3, 4]
    yards = list(range(1, 16))
    grid = np.zeros((len(downs), len(yards)))
    for i, down in enumerate(downs):
        rows = []
        for ydstogo in yards:
            state = dict(defaults)
            state["down"] = down
            state["ydstogo"] = ydstogo
            state["goal_to_go"] = int(ydstogo >= state["yardline_100"])
            state["is_red_zone"] = int(state["yardline_100"] <= 20)
            minutes = max(state["game_seconds_remaining"] / 60.0, 0.5)
            state["score_diff_per_minute"] = state["score_differential"] / minutes
            rows.append(state)
        frame = pd.DataFrame(rows)[FEATURE_COLUMNS]
        grid[i, :] = model.predict_proba(frame)[:, 1]

    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    image = ax.imshow(grid, cmap="magma", vmin=0.2, vmax=0.9, aspect="auto")
    ax.set_xticks(range(len(yards)), labels=yards)
    ax.set_yticks(range(len(downs)), labels=[f"{d}{'st' if d==1 else 'nd' if d==2 else 'rd' if d==3 else 'th'}" for d in downs])
    ax.set_xlabel("Yards to go")
    ax.set_ylabel("Down")
    ax.set_title("Predicted pass probability by down & distance")
    for i in range(len(downs)):
        for j in range(len(yards)):
            ax.text(
                j,
                i,
                f"{grid[i, j]:.2f}",
                ha="center",
                va="center",
                color=contrast_text_color(image.cmap(image.norm(grid[i, j]))),
                fontsize=8,
                fontweight="bold",
            )
    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("P(pass)", color=TEXT)
    cbar.ax.yaxis.set_tick_params(color=MUTED)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=MUTED)
    return _save(fig, path)
