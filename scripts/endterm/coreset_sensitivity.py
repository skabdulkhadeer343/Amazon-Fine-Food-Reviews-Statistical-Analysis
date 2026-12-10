"""Sensitivity coreset analysis for Slide 5 (Sensitivity histogram + Plots 3, 4, 5).

Holds all 20,004 features fixed and varies row sample size m across six sizes,
repeating the entire procedure (5 rough models, sensitivity scoring, weighted
coreset sampling, uniform baseline, and Ridge fitting) 5 times with new seeds.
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
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, root_mean_squared_error

PROCESSED_DIR = Path("data/processed")
REPORT_PATH = Path("reports/endterm/coreset_results.json")
FIG_DIR = Path("reports/endterm/figures")

ALPHA = 20.0
TOL = 1e-6
ROUGH_SAMPLE_SIZE = 2000
CORESET_SIZES = [5000, 10000, 20000, 40000, 80000, 120000]
REP_SEEDS = [101, 202, 303, 404, 505]


def per_point_loss(X, y, model, n_train: int) -> np.ndarray:
    """Compute per-point Ridge objective contribution f_i(w, b)."""
    residuals = X @ model.coef_ + model.intercept_ - y
    reg_per_point = (ALPHA / n_train) * float(np.sum(model.coef_ ** 2))
    return residuals ** 2 + reg_per_point


def param_vector(model) -> np.ndarray:
    """Flatten Ridge coefficients and intercept into one parameter vector."""
    return np.append(model.coef_, model.intercept_)


def log_log_slope(sizes: list[int], values: list[float]) -> float:
    """Estimate power-law slope d(log y)/d(log m) across positive values."""
    x = np.log10(np.asarray(sizes, dtype=np.float64))
    y = np.log10(np.maximum(np.asarray(values, dtype=np.float64), 1e-12))
    slope, _ = np.polyfit(x, y, 1)
    return float(slope)


def make_plots(payload: dict, rep0_p: np.ndarray) -> None:
    """Generate sensitivity distribution histogram and Plots 3, 4, and 5."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sizes = payload["coreset_sizes"]
    n_train = payload["n_train"]

    # 1. Sensitivity distribution histogram: s_i / S on a log-scaled x-axis
    fig, ax = plt.subplots(figsize=(8.0, 4.5), dpi=200)
    log_p = np.log10(rep0_p)
    bins = np.logspace(np.min(log_p), np.max(log_p), 60)
    ax.hist(rep0_p, bins=bins, color="#1f77b4", alpha=0.85, edgecolor="white", linewidth=0.4)
    ax.axvline(1.0 / n_train, color="#d62728", linestyle="--", linewidth=1.6, label=f"Uniform p = 1/n ({1.0/n_train:.2e})")
    ax.set_xscale("log")
    ax.set_xlabel("Normalized Sensitivity Score s_i / S (log scale)", fontsize=10.5)
    ax.set_ylabel("Number of Training Reviews", fontsize=10.5)
    ax.set_title(
        f"Sensitivity Score Distribution (S = {payload['sensitivity_summary']['total_S_median']:.3f}, "
        f"max α_t = {payload['sensitivity_summary']['max_alpha_t_median']:.3f})",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "sensitivity_histogram.png", bbox_inches="tight")
    plt.close(fig)

    # Helper for Plots 3, 4, 5
    plot_specs = [
        (
            "train_gap",
            "plot3_train_gap_vs_size.png",
            "Plot 3: Training Objective Gap vs. Coreset Size",
            "Median Training Gap  F(P, ω, y*)/opt − 1",
        ),
        (
            "test_gap",
            "plot4_test_gap_vs_size.png",
            "Plot 4: Test Objective Gap vs. Coreset Size",
            "Median Test Gap  |F(P_test, ω, y*)/opt − 1|",
        ),
        (
            "rel_l2_diff",
            "plot5_model_diff_vs_size.png",
            "Plot 5: Relative Parameter Difference vs. Coreset Size",
            "Median Relative L2 Difference  ‖y* − x*‖₂ / ‖x*‖₂",
        ),
    ]

    for metric_key, filename, title, ylabel in plot_specs:
        fig, ax = plt.subplots(figsize=(8.0, 4.7), dpi=200)
        for method_key, label, color, marker in [
            ("coreset", "Sensitivity Coreset (Weighted)", "#1f77b4", "o"),
            ("uniform", "Uniform Sample (Weighted n/m)", "#d62728", "^"),
        ]:
            med = np.array([payload["summary"][method_key][str(m)][f"{metric_key}_median"] for m in sizes])
            low = med - np.array([payload["summary"][method_key][str(m)][f"{metric_key}_min"] for m in sizes])
            high = np.array([payload["summary"][method_key][str(m)][f"{metric_key}_max"] for m in sizes]) - med
            ax.errorbar(
                sizes, med, yerr=[low, high],
                label=label, color=color, marker=marker, linewidth=2.0, capsize=4,
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(sizes)
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel("Coreset / Sample Size m (columns fixed at 20,004)", fontsize=10.5)
        ax.set_ylabel(ylabel, fontsize=10.5)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.grid(True, which="both", linestyle="--", alpha=0.32)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=True, fontsize=9.5)
        fig.tight_layout()
        fig.savefig(FIG_DIR / filename, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    X_train = load_npz(PROCESSED_DIR / "endterm_train_X.npz")
    X_test = load_npz(PROCESSED_DIR / "endterm_test_X.npz")
    targets = np.load(PROCESSED_DIR / "endterm_targets.npz")
    y_train = targets["y_train"]
    y_test = targets["y_test"]
    n_train, n_features = X_train.shape

    # Full optimal model x*
    t0 = time.perf_counter()
    full_model = Ridge(alpha=ALPHA, tol=TOL).fit(X_train, y_train)
    t_full = time.perf_counter() - t0
    opt = float(np.mean(per_point_loss(X_train, y_train, full_model, n_train)))
    x_star = param_vector(full_model)
    x_star_norm = float(np.linalg.norm(x_star))
    print(f"Full Ridge(alpha={ALPHA}): T_full={t_full:.3f}s | opt={opt:.6f} | ||x*||_2={x_star_norm:.4f}")

    all_runs = {
        "coreset": {str(m): [] for m in CORESET_SIZES},
        "uniform": {str(m): [] for m in CORESET_SIZES},
    }
    S_values = []
    max_alphas = []
    rep0_p = None

    for rep_idx, rep_seed in enumerate(REP_SEEDS):
        rng = np.random.default_rng(rep_seed)

        # Step 1 & 2: 5 cheap rough approximations + sensitivity scores
        tb0 = time.perf_counter()
        sens = np.zeros(n_train, dtype=np.float64)
        rep_alphas = []
        for t in range(5):
            r_rng = np.random.default_rng(rep_seed * 100 + t)
            idx_rough = r_rng.choice(n_train, size=ROUGH_SAMPLE_SIZE, replace=False)
            rough_mdl = Ridge(alpha=ALPHA, tol=TOL).fit(X_train[idx_rough], y_train[idx_rough])
            losses = per_point_loss(X_train, y_train, rough_mdl, n_train)
            F_sum = float(np.sum(losses))
            F_mean = F_sum / n_train
            rep_alphas.append(F_mean / opt)
            sens = np.maximum(sens, losses / F_sum + 1.0 / n_train)

        S = float(np.sum(sens))
        p_sens = sens / S
        t_sens_build = time.perf_counter() - tb0

        S_values.append(S)
        max_alphas.append(float(np.max(rep_alphas)))
        if rep_idx == 0:
            rep0_p = p_sens.copy()

        print(f"Rep {rep_idx + 1}/5 (seed={rep_seed}): S={S:.4f}, max_alpha_t={max_alphas[-1]:.4f}, sens_time={t_sens_build:.3f}s")

        # Step 3: Sample m points and train weighted coreset vs uniform sample
        for m in CORESET_SIZES:
            # Coreset
            ts0 = time.perf_counter()
            idx_c = rng.choice(n_train, size=m, replace=True, p=p_sens)
            w_c = 1.0 / (m * p_sens[idx_c])
            t_draw_c = time.perf_counter() - ts0

            tt0 = time.perf_counter()
            cm = Ridge(alpha=ALPHA, tol=TOL).fit(X_train[idx_c], y_train[idx_c], sample_weight=w_c)
            t_train_c = time.perf_counter() - tt0

            f_tr_c = float(np.mean(per_point_loss(X_train, y_train, cm, n_train)))
            f_te_c = float(np.mean(per_point_loss(X_test, y_test, cm, n_train)))
            l2_c = float(np.linalg.norm(param_vector(cm) - x_star) / x_star_norm)
            pred_c = cm.predict(X_test)
            all_runs["coreset"][str(m)].append({
                "seed": rep_seed,
                "train_gap": float(f_tr_c / opt - 1.0),
                "test_gap": float(abs(f_te_c / opt - 1.0)),
                "rel_l2_diff": l2_c,
                "test_rmse": float(root_mean_squared_error(y_test, pred_c)),
                "test_r2": float(r2_score(y_test, pred_c)),
                "t_build_total": float(t_sens_build + t_draw_c),
                "t_train": float(t_train_c),
            })

            # Uniform baseline (weighted by n/m to preserve exact regularization scale)
            tu0 = time.perf_counter()
            idx_u = rng.choice(n_train, size=m, replace=True)
            w_u = np.full(m, n_train / m, dtype=np.float64)
            t_draw_u = time.perf_counter() - tu0

            tt0 = time.perf_counter()
            um = Ridge(alpha=ALPHA, tol=TOL).fit(X_train[idx_u], y_train[idx_u], sample_weight=w_u)
            t_train_u = time.perf_counter() - tt0

            f_tr_u = float(np.mean(per_point_loss(X_train, y_train, um, n_train)))
            f_te_u = float(np.mean(per_point_loss(X_test, y_test, um, n_train)))
            l2_u = float(np.linalg.norm(param_vector(um) - x_star) / x_star_norm)
            pred_u = um.predict(X_test)
            all_runs["uniform"][str(m)].append({
                "seed": rep_seed,
                "train_gap": float(f_tr_u / opt - 1.0),
                "test_gap": float(abs(f_te_u / opt - 1.0)),
                "rel_l2_diff": l2_u,
                "test_rmse": float(root_mean_squared_error(y_test, pred_u)),
                "test_r2": float(r2_score(y_test, pred_u)),
                "t_build_total": float(t_draw_u),
                "t_train": float(t_train_u),
            })

    summary = {"coreset": {}, "uniform": {}}
    metrics = ["train_gap", "test_gap", "rel_l2_diff", "test_rmse", "test_r2", "t_build_total", "t_train"]
    for method in ["coreset", "uniform"]:
        for m in CORESET_SIZES:
            runs = all_runs[method][str(m)]
            entry = {}
            for key in metrics:
                vals = [r[key] for r in runs]
                entry[f"{key}_median"] = float(np.median(vals))
                entry[f"{key}_min"] = float(np.min(vals))
                entry[f"{key}_max"] = float(np.max(vals))
            summary[method][str(m)] = entry

    slopes = {}
    for method in ["coreset", "uniform"]:
        slopes[method] = {
            "plot3_train_gap_log_slope": log_log_slope(
                CORESET_SIZES, [summary[method][str(m)]["train_gap_median"] for m in CORESET_SIZES]
            ),
            "plot5_rel_l2_log_slope": log_log_slope(
                CORESET_SIZES, [summary[method][str(m)]["rel_l2_diff_median"] for m in CORESET_SIZES]
            ),
        }

    payload = {
        "model": f"Ridge(alpha={ALPHA}, tol={TOL})",
        "fixed_axis": "columns (d=20004 held fixed; rows varied)",
        "n_train": int(n_train),
        "n_features": int(n_features),
        "opt_train_loss": opt,
        "x_star_l2_norm": x_star_norm,
        "t_full": float(t_full),
        "rough_sample_size": ROUGH_SAMPLE_SIZE,
        "coreset_sizes": CORESET_SIZES,
        "rep_seeds": REP_SEEDS,
        "sensitivity_summary": {
            "total_S_runs": S_values,
            "total_S_median": float(np.median(S_values)),
            "max_alpha_t_runs": max_alphas,
            "max_alpha_t_median": float(np.median(max_alphas)),
            "rep0_p_min": float(np.min(rep0_p)),
            "rep0_p_median": float(np.median(rep0_p)),
            "rep0_p_max": float(np.max(rep0_p)),
        },
        "log_log_slopes": slopes,
        "summary": summary,
    }

    with REPORT_PATH.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    make_plots(payload, rep0_p)

    print("\n=== CORESET VS UNIFORM MEDIAN SUMMARY ===")
    for m in CORESET_SIZES:
        c = summary["coreset"][str(m)]
        u = summary["uniform"][str(m)]
        print(
            f"m={m:6d} | "
            f"TrainGap: C={c['train_gap_median']:.4f} vs U={u['train_gap_median']:.4f} | "
            f"TestGap: C={c['test_gap_median']:.4f} vs U={u['test_gap_median']:.4f} | "
            f"RelL2: C={c['rel_l2_diff_median']:.4f} vs U={u['rel_l2_diff_median']:.4f} | "
            f"RMSE: C={c['test_rmse_median']:.5f} vs U={u['test_rmse_median']:.5f}"
        )
    print("\nLog-log slopes:", json.dumps(slopes, indent=2))
    print(f"Saved {REPORT_PATH} and sensitivity/coreset plots to {FIG_DIR}")


if __name__ == "__main__":
    main()
