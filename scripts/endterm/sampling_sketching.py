"""Column sampling and sketching experiments for Slides 3 & 4 (Plots 1 & 2).

Holds all 239,569 training rows fixed and varies the column dimension k across
seven summary sizes, repeating each configuration 5 times with fresh seeds.
Compares Column-Norm Importance Sampling and CountSketch against Uniform Column
Sampling and the full 20,004-feature Ridge(alpha=20.0, tol=1e-6) baseline.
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
from scipy.sparse import csr_matrix, load_npz
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, root_mean_squared_error

PROCESSED_DIR = Path("data/processed")
REPORT_PATH = Path("reports/endterm/sampling_sketching_results.json")
FIG_DIR = Path("reports/endterm/figures")

ALPHA = 20.0
TOL = 1e-6
SUMMARY_SIZES = [100, 250, 500, 1000, 2500, 5000, 10000]
SEEDS = [101, 202, 303, 404, 505]


def fit_and_score(X_tr, y_tr, X_te, y_te) -> tuple[float, float, float]:
    """Train Ridge(alpha=20.0, tol=1e-6) and return (train_time, test_rmse, test_r2)."""
    t0 = time.perf_counter()
    model = Ridge(alpha=ALPHA, tol=TOL)
    model.fit(X_tr, y_tr)
    train_time = time.perf_counter() - t0
    preds = model.predict(X_te)
    return (
        float(train_time),
        float(root_mean_squared_error(y_te, preds)),
        float(r2_score(y_te, preds)),
    )


def summarize_runs(runs: list[dict]) -> dict:
    """Compute median, min, and max across the 5 seed repetitions."""
    rmses = [r["test_rmse"] for r in runs]
    r2s = [r["test_r2"] for r in runs]
    t_builds = [r["t_build"] for r in runs]
    t_trains = [r["t_train"] for r in runs]
    t_totals = [r["t_build"] + r["t_train"] for r in runs]
    return {
        "rmse_median": float(np.median(rmses)),
        "rmse_min": float(np.min(rmses)),
        "rmse_max": float(np.max(rmses)),
        "r2_median": float(np.median(r2s)),
        "r2_min": float(np.min(r2s)),
        "r2_max": float(np.max(r2s)),
        "t_build_median": float(np.median(t_builds)),
        "t_train_median": float(np.median(t_trains)),
        "t_total_median": float(np.median(t_totals)),
        "t_total_min": float(np.min(t_totals)),
        "t_total_max": float(np.max(t_totals)),
    }


def plot_results(payload: dict) -> None:
    """Generate Slide 3 (Plot 1: RMSE & R^2) and Slide 4 (Plot 2: Time vs Size)."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sizes = payload["summary_sizes"]
    full_rmse = payload["full_model"]["test_rmse"]
    full_r2 = payload["full_model"]["test_r2"]
    t_full = payload["full_model"]["t_full"]

    methods = [
        ("col_norm", "Column-Norm Importance Sampling", "#1f77b4", "o"),
        ("count_sketch", "CountSketch Column Projection", "#2ca02c", "s"),
        ("uniform", "Uniform Column Sampling (Baseline)", "#d62728", "^"),
    ]

    # Plot 1A: Test RMSE vs Summary Size k (with min-max error bars)
    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=200)
    ax.axhline(full_rmse, color="black", linestyle="--", linewidth=1.6, label=f"Full Model (d=20,004, RMSE={full_rmse:.4f})")
    for key, label, color, marker in methods:
        stats = [payload["results"][key][str(k)] for k in sizes]
        med = np.array([s["rmse_median"] for s in stats])
        yerr_low = med - np.array([s["rmse_min"] for s in stats])
        yerr_high = np.array([s["rmse_max"] for s in stats]) - med
        ax.errorbar(
            sizes, med, yerr=[yerr_low, yerr_high],
            label=label, color=color, marker=marker, linewidth=2.0, capsize=4,
        )
    ax.set_xscale("log")
    ax.set_xticks(sizes)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Summary Size k (Number of Kept / Sketched Columns, rows fixed at 239,569)", fontsize=10.5)
    ax.set_ylabel("Test RMSE (median ± min–max over 5 seeds)", fontsize=10.5)
    ax.set_title("Plot 1: Test RMSE vs. Column Summary Size", fontsize=12, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "plot1_test_rmse_vs_size.png", bbox_inches="tight")
    plt.close(fig)

    # Plot 1B: Test R^2 vs Summary Size k (companion view)
    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=200)
    ax.axhline(full_r2, color="black", linestyle="--", linewidth=1.6, label=f"Full Model (d=20,004, R²={full_r2:.4f})")
    for key, label, color, marker in methods:
        stats = [payload["results"][key][str(k)] for k in sizes]
        med = np.array([s["r2_median"] for s in stats])
        yerr_low = med - np.array([s["r2_min"] for s in stats])
        yerr_high = np.array([s["r2_max"] for s in stats]) - med
        ax.errorbar(
            sizes, med, yerr=[yerr_low, yerr_high],
            label=label, color=color, marker=marker, linewidth=2.0, capsize=4,
        )
    ax.set_xscale("log")
    ax.set_xticks(sizes)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Summary Size k (Number of Kept / Sketched Columns)", fontsize=10.5)
    ax.set_ylabel("Test R² (median ± min–max over 5 seeds)", fontsize=10.5)
    ax.set_title("Plot 1 (Companion): Test R² vs. Column Summary Size", fontsize=12, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "plot1_test_r2_vs_size.png", bbox_inches="tight")
    plt.close(fig)

    # Plot 2: Time vs Summary Size k
    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=200)
    ax.axhline(t_full, color="black", linestyle="--", linewidth=1.6, label=f"Full Model T_full ({t_full:.2f}s)")

    cn_train = [payload["results"]["col_norm"][str(k)]["t_train_median"] for k in sizes]
    cn_tot = [payload["results"]["col_norm"][str(k)]["t_total_median"] for k in sizes]
    cs_train = [payload["results"]["count_sketch"][str(k)]["t_train_median"] for k in sizes]
    cs_tot = [payload["results"]["count_sketch"][str(k)]["t_total_median"] for k in sizes]
    un_tot = [payload["results"]["uniform"][str(k)]["t_total_median"] for k in sizes]

    ax.plot(sizes, cn_train, color="#1f77b4", linestyle=":", marker="o", linewidth=1.8, label="Col-Norm: T_train only")
    ax.plot(sizes, cn_tot, color="#1f77b4", linestyle="-", marker="o", linewidth=2.2, label="Col-Norm: T_build + T_train")
    ax.plot(sizes, cs_train, color="#2ca02c", linestyle=":", marker="s", linewidth=1.8, label="CountSketch: T_train only")
    ax.plot(sizes, cs_tot, color="#2ca02c", linestyle="-", marker="s", linewidth=2.2, label="CountSketch: T_build + T_train")
    ax.plot(sizes, un_tot, color="#d62728", linestyle="-", marker="^", linewidth=2.0, label="Uniform: T_build + T_train")

    ax.set_xscale("log")
    ax.set_xticks(sizes)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Summary Size k (Number of Kept / Sketched Columns)", fontsize=10.5)
    ax.set_ylabel("Median Time (seconds)", fontsize=10.5)
    ax.set_title("Plot 2: Runtime vs. Column Summary Size", fontsize=12, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, fontsize=8.5, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "plot2_time_vs_size.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    X_train = load_npz(PROCESSED_DIR / "endterm_train_X.npz")
    X_test = load_npz(PROCESSED_DIR / "endterm_test_X.npz")
    targets = np.load(PROCESSED_DIR / "endterm_targets.npz")
    y_train = targets["y_train"]
    y_test = targets["y_test"]
    _, d = X_train.shape

    # Warm up BLAS/SciPy once, then time Full Model median over 5 runs for stable T_full.
    _ = Ridge(alpha=ALPHA, tol=TOL).fit(X_train[:1000], y_train[:1000])
    full_times = []
    full_rmse = 0.0
    full_r2 = 0.0
    for _ in range(5):
        t_full, full_rmse, full_r2 = fit_and_score(X_train, y_train, X_test, y_test)
        full_times.append(t_full)
    t_full_med = float(np.median(full_times))
    print(f"Full Ridge(alpha={ALPHA}, tol={TOL}): T_full(med)={t_full_med:.3f}s | RMSE={full_rmse:.5f} | R2={full_r2:.5f}")

    # Convert to CSC once outside timing? No, include slicing cost honestly from CSR.
    results = {"col_norm": {}, "count_sketch": {}, "uniform": {}}

    for k in SUMMARY_SIZES:
        cn_runs, cs_runs, un_runs = [], [], []
        for seed in SEEDS:
            rng = np.random.default_rng(seed + k)

            # 1. Column-Norm Importance Sampling (build = compute col norms on train + sample + slice train)
            t0 = time.perf_counter()
            col_norms_sq = np.asarray(X_train.power(2).sum(axis=0)).ravel().astype(np.float64) + 1e-12
            p_cn = col_norms_sq / col_norms_sq.sum()
            cols_cn = rng.choice(d, size=k, replace=False, p=p_cn)
            X_tr_cn = X_train[:, cols_cn]
            tb_cn = time.perf_counter() - t0
            X_te_cn = X_test[:, cols_cn]
            tt_cn, rmse_cn, r2_cn = fit_and_score(X_tr_cn, y_train, X_te_cn, y_test)
            cn_runs.append({"seed": seed, "t_build": tb_cn, "t_train": tt_cn, "test_rmse": rmse_cn, "test_r2": r2_cn})

            # 2. CountSketch Projection (build = generate sparse sketch matrix P + project train)
            t0 = time.perf_counter()
            buckets = rng.integers(0, k, size=d)
            signs = rng.choice([-1.0, 1.0], size=d).astype(np.float32)
            P = csr_matrix((signs, (np.arange(d), buckets)), shape=(d, k), dtype=np.float32)
            X_tr_cs = X_train @ P
            tb_cs = time.perf_counter() - t0
            X_te_cs = X_test @ P
            tt_cs, rmse_cs, r2_cs = fit_and_score(X_tr_cs, y_train, X_te_cs, y_test)
            cs_runs.append({"seed": seed, "t_build": tb_cs, "t_train": tt_cs, "test_rmse": rmse_cs, "test_r2": r2_cs})

            # 3. Uniform Column Sampling Baseline
            t0 = time.perf_counter()
            cols_un = rng.choice(d, size=k, replace=False)
            X_tr_un = X_train[:, cols_un]
            tb_un = time.perf_counter() - t0
            X_te_un = X_test[:, cols_un]
            tt_un, rmse_un, r2_un = fit_and_score(X_tr_un, y_train, X_te_un, y_test)
            un_runs.append({"seed": seed, "t_build": tb_un, "t_train": tt_un, "test_rmse": rmse_un, "test_r2": r2_un})

        results["col_norm"][str(k)] = summarize_runs(cn_runs)
        results["count_sketch"][str(k)] = summarize_runs(cs_runs)
        results["uniform"][str(k)] = summarize_runs(un_runs)

        for key in ["col_norm", "count_sketch", "uniform"]:
            s = results[key][str(k)]
            s["speedup_vs_full"] = float(t_full_med / s["t_total_median"])

        print(
            f"k={k:5d} | "
            f"ColNorm RMSE={results['col_norm'][str(k)]['rmse_median']:.5f} ({results['col_norm'][str(k)]['speedup_vs_full']:.2f}x) | "
            f"CountSketch RMSE={results['count_sketch'][str(k)]['rmse_median']:.5f} ({results['count_sketch'][str(k)]['speedup_vs_full']:.2f}x) | "
            f"Uniform RMSE={results['uniform'][str(k)]['rmse_median']:.5f} ({results['uniform'][str(k)]['speedup_vs_full']:.2f}x)"
        )

    payload = {
        "model": f"Ridge(alpha={ALPHA}, tol={TOL})",
        "fixed_axis": "rows (n_train=239569 held fixed; columns varied)",
        "summary_sizes": SUMMARY_SIZES,
        "seeds": SEEDS,
        "full_model": {
            "d": int(d),
            "t_full": t_full_med,
            "t_full_runs": full_times,
            "test_rmse": full_rmse,
            "test_r2": full_r2,
        },
        "results": results,
    }

    with REPORT_PATH.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    plot_results(payload)
    print(f"\nSaved {REPORT_PATH} and Plots 1 & 2 to {FIG_DIR}")


if __name__ == "__main__":
    main()
