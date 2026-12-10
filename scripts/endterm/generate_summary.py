"""Generate Slide 1-6 summary tables and End-Term conclusions from saved JSON reports."""

import json
from pathlib import Path

REPORT_DIR = Path("reports/endterm")
OUT_PATH = REPORT_DIR / "slide_summary.md"


def main() -> None:
    data = json.loads((REPORT_DIR / "data_summary.json").read_text(encoding="utf-8"))
    baselines = json.loads((REPORT_DIR / "baseline_models.json").read_text(encoding="utf-8"))
    sampling = json.loads((REPORT_DIR / "sampling_sketching_results.json").read_text(encoding="utf-8"))
    coreset = json.loads((REPORT_DIR / "coreset_results.json").read_text(encoding="utf-8"))

    lines = [
        "# End-Term Presentation Summary (All Verified Numbers)",
        "",
        "## Slide 1 — Data & Problem",
        f"- **Dataset:** Stanford SNAP Amazon Fine Food Reviews (`finefoods.txt`), {data['raw_split_rows']['total']:,} cleaned rows; {data['eligible_valid_vote_rows']['total']:,} eligible valid-vote reviews.",
        f"- **Encoded Size:** {data['eligible_valid_vote_rows']['train']:,} train rows × {data['features']['total_features']:,} features (4 structured + 20,000 TF-IDF) = **{data['features']['train_samples_times_features']:,}** entries (≥ 3,000,000).",
        f"- **Train/Test Split:** Fixed product-grouped 80/20 split (`seed=42`, 0 overlapping products): {data['eligible_valid_vote_rows']['train']:,} train ({data['unique_products']['train']:,} products) / {data['eligible_valid_vote_rows']['test']:,} test ({data['unique_products']['test']:,} products).",
        "- **Problem Statement:** Predict review helpfulness rate (`HelpfulnessNumerator / HelpfulnessDenominator`) from structured review metadata and review text.",
        "",
        "## Slide 2 — Full Model Comparison",
        "| Model | T_full (s) | Test RMSE | Test R² | Test MAE |",
        "|---|---:|---:|---:|---:|",
    ]
    for m in baselines["models"]:
        lines.append(
            f"| {m['name']} | {m['train_time_seconds']:.2f} | {m['test_rmse']:.5f} | {m['test_r2']:.5f} | {m['test_mae']:.5f} |"
        )

    t_full = sampling["full_model"]["t_full"]
    full_rmse = sampling["full_model"]["test_rmse"]
    full_r2 = sampling["full_model"]["test_r2"]
    lines.extend([
        "",
        "## Slides 3 & 4 — Column Sampling / Sketching & Speed-Up (Rows fixed at 239,569)",
        f"- **Full Reference (`Ridge(alpha=20.0, tol=1e-6)`):** `T_full = {t_full:.3f}s`, `RMSE = {full_rmse:.5f}`, `R² = {full_r2:.5f}`",
        "",
        "| k | Col-Norm RMSE | CountSketch RMSE | Uniform RMSE | Col-Norm T_total (s) | Col-Norm Speed-Up | CountSketch Speed-Up | Uniform Speed-Up |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for k in sampling["summary_sizes"]:
        cn = sampling["results"]["col_norm"][str(k)]
        cs = sampling["results"]["count_sketch"][str(k)]
        un = sampling["results"]["uniform"][str(k)]
        lines.append(
            f"| {k:,} | {cn['rmse_median']:.5f} | {cs['rmse_median']:.5f} | {un['rmse_median']:.5f} | "
            f"{cn['t_total_median']:.3f} | {cn['speedup_vs_full']:.2f}× | {cs['speedup_vs_full']:.2f}× | {un['speedup_vs_full']:.2f}× |"
        )

    lines.extend([
        "",
        "## Slide 5 — Sensitivity Coreset Analysis (Columns fixed at 20,004)",
        f"- **Rough Approximations:** 5 uniform-2,000-row Ridge models per repetition; median max `α_t = {coreset['sensitivity_summary']['max_alpha_t_median']:.4f}`.",
        f"- **Total Sensitivity:** Median `S = {coreset['sensitivity_summary']['total_S_median']:.4f}`.",
        f"- **Plot 3 vs Plot 5 Slopes (Coreset):** Plot 3 log-log slope = `{coreset['log_log_slopes']['coreset']['plot3_train_gap_log_slope']:.3f}` vs Plot 5 log-log slope = `{coreset['log_log_slopes']['coreset']['plot5_rel_l2_log_slope']:.3f}` (approx. 1/2 ratio due to quadratic loss curvature near `x*`).",
        "",
        "| m | Coreset Train Gap | Uniform Train Gap | Coreset Test Gap | Uniform Test Gap | Coreset Rel L2 | Uniform Rel L2 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for m in coreset["coreset_sizes"]:
        c = coreset["summary"]["coreset"][str(m)]
        u = coreset["summary"]["uniform"][str(m)]
        lines.append(
            f"| {m:,} | {c['train_gap_median']:.4f} | {u['train_gap_median']:.4f} | "
            f"{c['test_gap_median']:.4f} | {u['test_gap_median']:.4f} | "
            f"{c['rel_l2_diff_median']:.4f} | {u['rel_l2_diff_median']:.4f} |"
        )

    # Slide 6 recommendation: k=2500 Col-Norm & m=40000 Coreset
    cn_2500 = sampling["results"]["col_norm"]["2500"]
    un_2500 = sampling["results"]["uniform"]["2500"]
    c_40k = coreset["summary"]["coreset"]["40000"]
    u_40k = coreset["summary"]["uniform"]["40000"]
    lines.extend([
        "",
        "## Slide 6 — Recommended Operating Summary & Conclusion",
        f"- **Recommended Column Summary (`k = 2,500`, 87.5% feature reduction via Column-Norm Importance Sampling):**",
        f"  - Test RMSE changes from `{full_rmse:.5f}` to `{cn_2500['rmse_median']:.5f}` (`+{cn_2500['rmse_median'] - full_rmse:.5f}`); Test R² changes from `{full_r2:.5f}` to `{cn_2500['r2_median']:.5f}` (`{cn_2500['r2_median'] - full_r2:.5f}`).",
        f"  - End-to-end time drops from `{t_full:.3f}s` to `{cn_2500['t_total_median']:.3f}s` (`{cn_2500['speedup_vs_full']:.2f}×` speed-up, saving `{t_full - cn_2500['t_total_median']:.3f}s` / `{(1 - cn_2500['t_total_median']/t_full)*100:.1f}%`).",
        f"  - Beats Uniform Column Sampling (`RMSE = {un_2500['rmse_median']:.5f}`, `R² = {un_2500['r2_median']:.5f}`) by `{un_2500['rmse_median'] - cn_2500['rmse_median']:.5f}` RMSE (`+{cn_2500['r2_median'] - un_2500['r2_median']:.5f}` R²).",
        f"- **Sensitivity Coreset at `m = 40,000` (16.7% of training rows):**",
        f"  - Cuts training gap from `{u_40k['train_gap_median']:.4f}` (Uniform) to `{c_40k['train_gap_median']:.4f}` (`{(1 - c_40k['train_gap_median']/u_40k['train_gap_median'])*100:.1f}%` lower gap), test gap from `{u_40k['test_gap_median']:.4f}` to `{c_40k['test_gap_median']:.4f}`, and relative L2 parameter error from `{u_40k['rel_l2_diff_median']:.4f}` to `{c_40k['rel_l2_diff_median']:.4f}`.",
    ])

    OUT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
