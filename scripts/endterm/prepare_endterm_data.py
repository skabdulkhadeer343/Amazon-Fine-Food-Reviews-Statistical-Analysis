"""Prepare and cache leak-free train/test feature matrices for End-Term models.

Reuses the exact Midterm product-grouped 80/20 split (seed=42) and eligible
positive-vote filter from `scripts/tests/test4_text_prediction.py`. Fits all
preprocessing (imputation, scaling, and TF-IDF vocabulary/IDF weights) strictly
on the exploration (training) split and transforms the confirmation (test) split.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack, save_npz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

EXPLORATION_PATH = Path("data/splits/exploration.csv.gz")
CONFIRMATION_PATH = Path("data/splits/confirmation.csv.gz")
PROCESSED_DIR = Path("data/processed")
REPORT_PATH = Path("reports/endterm/data_summary.json")

STRUCTURED_FEATURES = [
    "Score",
    "ReviewLengthChars",
    "SummaryLengthChars",
    "ReviewYear",
]


def load_eligible(path: Path) -> pd.DataFrame:
    """Load split CSV and filter to reviews with valid positive helpfulness votes."""
    df = pd.read_csv(path, compression="gzip")

    for col in [
        "Score",
        "ReviewLengthChars",
        "SummaryLengthChars",
        "HelpfulnessNumerator",
        "HelpfulnessDenominator",
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["ReviewDateUTC"] = pd.to_datetime(
        df["ReviewDateUTC"], errors="coerce", utc=True
    )
    df["ReviewYear"] = df["ReviewDateUTC"].dt.year

    num = df["HelpfulnessNumerator"]
    den = df["HelpfulnessDenominator"]
    valid = num.notna() & den.notna() & num.ge(0) & den.gt(0) & num.le(den)

    required = STRUCTURED_FEATURES + ["ProductId", "Summary", "Text"]
    df = df.loc[valid].dropna(subset=required).copy()

    df["TargetHelpfulnessRate"] = (
        df["HelpfulnessNumerator"] / df["HelpfulnessDenominator"]
    )
    df["ReviewText"] = (
        df["Summary"].fillna("").astype(str)
        + " "
        + df["Text"].fillna("").astype(str)
    )
    return df.reset_index(drop=True)


def main() -> None:
    t0 = time.perf_counter()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    raw_train_rows = len(pd.read_csv(EXPLORATION_PATH, compression="gzip", usecols=["ProductId"]))
    raw_test_rows = len(pd.read_csv(CONFIRMATION_PATH, compression="gzip", usecols=["ProductId"]))

    train_df = load_eligible(EXPLORATION_PATH)
    test_df = load_eligible(CONFIRMATION_PATH)

    if train_df.empty or test_df.empty:
        raise ValueError("No eligible training or confirmation rows found.")

    # Fit TF-IDF on exploration (training) data only to prevent test leakage.
    vectorizer = TfidfVectorizer(
        max_features=20000,
        min_df=5,
        ngram_range=(1, 2),
        stop_words="english",
        dtype=np.float32,
    )
    X_text_train = vectorizer.fit_transform(train_df["ReviewText"])
    X_text_test = vectorizer.transform(test_df["ReviewText"])

    # Fit imputer and scaler on exploration (training) structured features only.
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_struct_train = scaler.fit_transform(
        imputer.fit_transform(train_df[STRUCTURED_FEATURES])
    ).astype(np.float32)
    X_struct_test = scaler.transform(
        imputer.transform(test_df[STRUCTURED_FEATURES])
    ).astype(np.float32)

    X_train = hstack([csr_matrix(X_struct_train), X_text_train], format="csr")
    X_test = hstack([csr_matrix(X_struct_test), X_text_test], format="csr")

    y_train = train_df["TargetHelpfulnessRate"].to_numpy(dtype=np.float64)
    y_test = test_df["TargetHelpfulnessRate"].to_numpy(dtype=np.float64)

    save_npz(PROCESSED_DIR / "endterm_train_X.npz", X_train)
    save_npz(PROCESSED_DIR / "endterm_test_X.npz", X_test)
    np.savez(
        PROCESSED_DIR / "endterm_targets.npz",
        y_train=y_train,
        y_test=y_test,
    )

    n_train, n_features = X_train.shape
    n_test = X_test.shape[0]
    total_entries = int(n_train) * int(n_features)

    summary = {
        "split_method": "product-grouped 80/20 split (seed=42, zero product overlap)",
        "raw_split_rows": {
            "exploration": int(raw_train_rows),
            "confirmation": int(raw_test_rows),
            "total": int(raw_train_rows + raw_test_rows),
        },
        "eligible_valid_vote_rows": {
            "train": int(n_train),
            "test": int(n_test),
            "total": int(n_train + n_test),
            "train_fraction": float(n_train / (n_train + n_test)),
        },
        "unique_products": {
            "train": int(train_df["ProductId"].nunique()),
            "test": int(test_df["ProductId"].nunique()),
        },
        "features": {
            "structured_count": len(STRUCTURED_FEATURES),
            "structured_names": STRUCTURED_FEATURES,
            "tfidf_count": int(X_text_train.shape[1]),
            "total_features": int(n_features),
            "train_samples_times_features": total_entries,
            "three_million_requirement_met": total_entries >= 3_000_000,
            "train_nnz": int(X_train.nnz),
            "train_density": float(X_train.nnz / total_entries),
        },
        "target_stats": {
            "name": "HelpfulnessRate = HelpfulnessNumerator / HelpfulnessDenominator",
            "train_mean": float(np.mean(y_train)),
            "train_std": float(np.std(y_train)),
            "test_mean": float(np.mean(y_test)),
            "test_std": float(np.std(y_test)),
        },
        "prep_time_seconds": float(time.perf_counter() - t0),
    }

    with REPORT_PATH.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"\nSaved cached matrices to {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
