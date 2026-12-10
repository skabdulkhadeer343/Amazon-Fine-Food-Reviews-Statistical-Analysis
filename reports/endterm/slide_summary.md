# End-Term Presentation Summary (All Verified Numbers)

## Slide 1 — Data & Problem
- **Dataset:** Stanford SNAP Amazon Fine Food Reviews (`finefoods.txt`), 568,173 cleaned rows; 298,295 eligible valid-vote reviews.
- **Encoded Size:** 239,569 train rows × 20,004 features (4 structured + 20,000 TF-IDF) = **4,792,338,276** entries (≥ 3,000,000).
- **Train/Test Split:** Fixed product-grouped 80/20 split (`seed=42`, 0 overlapping products): 239,569 train (39,522 products) / 58,726 test (9,794 products).
- **Problem Statement:** Predict review helpfulness rate (`HelpfulnessNumerator / HelpfulnessDenominator`) from structured review metadata and review text.

## Slide 2 — Full Model Comparison
| Model | T_full (s) | Test RMSE | Test R² | Test MAE |
|---|---:|---:|---:|---:|
| Ridge (alpha=20.0, Primary) | 1.13 | 0.30366 | 0.23968 | 0.22963 |
| Ridge (alpha=1.0, Midterm) | 4.23 | 0.30000 | 0.25787 | 0.22454 |
| SGDRegressor (L2, Full) | 1.16 | 0.31352 | 0.18948 | 0.23828 |
| LinearSVR (C=0.1, Full) | 19.51 | 0.32228 | 0.14354 | 0.20037 |
| DecisionTree (depth=10) | 6.64 | 0.31417 | 0.18612 | 0.23781 |
| Ridge (Structured Only) | 0.01 | 0.32209 | 0.14457 | 0.24881 |

## Slides 3 & 4 — Column Sampling / Sketching & Speed-Up (Rows fixed at 239,569)
- **Full Reference (`Ridge(alpha=20.0, tol=1e-6)`):** `T_full = 1.169s`, `RMSE = 0.30366`, `R² = 0.23968`

| k | Col-Norm RMSE | CountSketch RMSE | Uniform RMSE | Col-Norm T_total (s) | Col-Norm Speed-Up | CountSketch Speed-Up | Uniform Speed-Up |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 0.32112 | 0.32137 | 0.34766 | 0.234 | 5.00× | 3.92× | 49.14× |
| 250 | 0.31991 | 0.31994 | 0.34661 | 0.296 | 3.95× | 3.06× | 29.50× |
| 500 | 0.31822 | 0.31860 | 0.34553 | 0.395 | 2.96× | 2.26× | 17.61× |
| 1,000 | 0.31706 | 0.31694 | 0.34390 | 0.494 | 2.37× | 1.61× | 14.27× |
| 2,500 | 0.31375 | 0.31393 | 0.33757 | 0.689 | 1.70× | 1.12× | 7.07× |
| 5,000 | 0.31076 | 0.31075 | 0.33158 | 0.848 | 1.38× | 1.01× | 5.05× |
| 10,000 | 0.30697 | 0.30792 | 0.31069 | 1.045 | 1.12× | 0.97× | 2.64× |

## Slide 5 — Sensitivity Coreset Analysis (Columns fixed at 20,004)
- **Rough Approximations:** 5 uniform-2,000-row Ridge models per repetition; median max `α_t = 1.1171`.
- **Total Sensitivity:** Median `S = 2.1196`.
- **Plot 3 vs Plot 5 Slopes (Coreset):** Plot 3 log-log slope = `-0.926` vs Plot 5 log-log slope = `-0.411` (approx. 1/2 ratio due to quadratic loss curvature near `x*`).

| m | Coreset Train Gap | Uniform Train Gap | Coreset Test Gap | Uniform Test Gap | Coreset Rel L2 | Uniform Rel L2 |
|---:|---:|---:|---:|---:|---:|---:|
| 5,000 | 0.4672 | 0.4421 | 0.5076 | 0.4840 | 2.0807 | 2.1999 |
| 10,000 | 0.2920 | 0.3234 | 0.3410 | 0.3689 | 1.7570 | 1.9531 |
| 20,000 | 0.1545 | 0.2002 | 0.2111 | 0.2474 | 1.3500 | 1.5777 |
| 40,000 | 0.0786 | 0.1091 | 0.1370 | 0.1627 | 0.9926 | 1.1813 |
| 80,000 | 0.0387 | 0.0571 | 0.0962 | 0.1125 | 0.7061 | 0.8597 |
| 120,000 | 0.0261 | 0.0382 | 0.0837 | 0.0946 | 0.5818 | 0.7059 |

## Slide 6 — Recommended Operating Summary & Conclusion
- **Recommended Column Summary (`k = 2,500`, 87.5% feature reduction via Column-Norm Importance Sampling):**
  - Test RMSE changes from `0.30366` to `0.31375` (`+0.01010`); Test R² changes from `0.23968` to `0.18827` (`-0.05141`).
  - End-to-end time drops from `1.169s` to `0.689s` (`1.70×` speed-up, saving `0.480s` / `41.1%`).
  - Beats Uniform Column Sampling (`RMSE = 0.33757`, `R² = 0.06034`) by `0.02382` RMSE (`+0.12793` R²).
- **Sensitivity Coreset at `m = 40,000` (16.7% of training rows):**
  - Cuts training gap from `0.1091` (Uniform) to `0.0786` (`27.9%` lower gap), test gap from `0.1627` to `0.1370`, and relative L2 parameter error from `1.1813` to `0.9926`.
