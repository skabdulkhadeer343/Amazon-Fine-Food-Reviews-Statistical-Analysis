"""Train and benchmark full-dataset models for Slide 2 of the End-Term presentation.

Evaluates the primary Ridge regression model alongside alternative models on
the fixed product-grouped exploration/confirmation split, reporting test RMSE,
R^2, MAE, and full training wall-clock time (T_full).
"""

import json
import os
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import load_npz
from sklearn.linear_model import Ridge, SGDRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.svm import LinearSVR
from sklearn.tree import DecisionTreeRegressor

PROCESSED_DIR = Path("data/processed")
REPORT_PATH = Path("reports/endterm/baseline_models.json")
FIG_PATH = Path("reports/endterm/figures/slide2_model_comparison.png")


def evaluate_model(name: str, model, X_train, y_train, X_test, y_test) -> dict:
    """Fit model on full training split and record timing and test metrics."""
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    pred_train = model.predict(X_train)
    pred_test = model.predict(X_test)

    return {
        "name": name,
        "train_time_seconds": float(train_time),
        "train_rmse": float(root_mean_squared_error(y_train, pred_train)),
        "train_r2": float(r2_score(y_train, pred_train)),
        "test_rmse": float(root_mean_squared_error(y_test, pred_test)),
        "test_r2": float(r2_score(y_test, pred_test)),
        "test_mae": float(mean_absolute_error(y_test, pred_test)),
    }


def make_figure(results: list[dict]) -> None:
    """Save clean side-by-side Slide 2 comparison bar chart."""
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    names = [r["name"] for r in results]
    rmses = [r["test_rmse"] for r in results]
    r2s = [r["test_r2"] for r in results]
    times = [r["train_time_seconds"] for r in results]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=200)
    colors = ["#1f77b4" if i == 0 else "#7f8c8d" for i in range(len(names))]

    for ax, vals, title, fmt in [
        (axes[0], rmses, "Test RMSE (lower is better)", "{:.4f}"),
        (axes[1], r2s, "Test R² (higher is better)", "{:.4f}"),
        (axes[2], times, "Full Training Time T_full (s)", "{:.2f}s"),
    ]:
        bars = ax.barh(names[::-1], vals[::-1], color=colors[::-1], height=0.58)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        xmax = max(vals) * 1.22 if max(vals) > 0 else 1.0
        ax.set_xlim(0, xmax)
        for bar, val in zip(bars, vals[::-1]):
            ax.text(
                val + xmax * 0.02,
                bar.get_y() + bar.get_height() / 2,
                fmt.format(val),
                va="center",
                fontsize=9,
            )

    axes[1].tick_params(labelleft=False)
    axes[2].tick_params(labelleft=False)
    fig.suptitle("Slide 2: Full-Dataset Model Comparison (239,569 train / 58,726 test)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_PATH, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    X_train = load_npz(PROCESSED_DIR / "endterm_train_X.npz")
    X_test = load_npz(PROCESSED_DIR / "endterm_test_X.npz")
    targets = np.load(PROCESSED_DIR / "endterm_targets.npz")
    y_train = targets["y_train"]
    y_test = targets["y_test"]

    models = [
        ("Ridge (alpha=20.0, Primary)", Ridge(alpha=20.0, tol=1e-6), X_train, X_test),
        ("Ridge (alpha=1.0, Midterm)", Ridge(alpha=1.0, tol=1e-6), X_train, X_test),
        (
            "SGDRegressor (L2, Full)",
            SGDRegressor(
                loss="squared_error",
                penalty="l2",
                alpha=1e-4,
                max_iter=100,
                tol=1e-4,
                random_state=42,
            ),
            X_train,
            X_test,
        ),
        (
            "LinearSVR (C=0.1, Full)",
            LinearSVR(C=0.1, random_state=42, max_iter=3000),
            X_train,
            X_test,
        ),
        (
            "DecisionTree (depth=10)",
            DecisionTreeRegressor(max_depth=10, min_samples_leaf=50, random_state=42),
            X_train,
            X_test,
        ),
        (
            "Ridge (Structured Only)",
            Ridge(alpha=20.0, tol=1e-6),
            X_train[:, :4],
            X_test[:, :4],
        ),
    ]

    results = []
    for name, mdl, Xtr, Xte in models:
        res = evaluate_model(name, mdl, Xtr, y_train, Xte, y_test)
        results.append(res)
        print(
            f"{res['name']:26s} | T_full={res['train_time_seconds']:6.2f}s | "
            f"RMSE={res['test_rmse']:.5f} | R2={res['test_r2']:.5f} | MAE={res['test_mae']:.5f}"
        )

    payload = {
        "n_train": int(X_train.shape[0]),
        "n_test": int(X_test.shape[0]),
        "n_features": int(X_train.shape[1]),
        "models": results,
    }
    with REPORT_PATH.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    make_figure(results)
    print(f"\nSaved {REPORT_PATH} and {FIG_PATH}")


if __name__ == "__main__":
    main()
