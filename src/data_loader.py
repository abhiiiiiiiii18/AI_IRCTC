"""
data_loader.py
--------------
Loads and validates the raw Indian Railways train delay dataset.
"""

import os
import pandas as pd
import numpy as np

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")


def load_raw_delay_dataset(filename: str = "train_delay.csv") -> pd.DataFrame:
    """
    Loads the main 1.5M-record Indian Railways train delay CSV.
    Prints a validation summary (shape, dtypes, nulls, class balance).
    """
    path = os.path.join(RAW_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at {path}.\n"
            "Run: python src/download_data.py  to fetch it from Kaggle."
        )

    print(f"[data_loader] Loading dataset from: {path}")
    df = pd.read_csv(path, low_memory=False)
    _validate(df)
    return df


def load_pnr_dataset(filename: str = "pnr_confirmation.csv") -> pd.DataFrame:
    """Loads the 30K-record PNR confirmation dataset."""
    path = os.path.join(RAW_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"PNR dataset not found at {path}.\n"
            "Run: python src/download_data.py  to fetch it from Kaggle."
        )
    df = pd.read_csv(path, low_memory=False)
    print(f"[data_loader] PNR Dataset loaded — shape: {df.shape}")
    return df


def _validate(df: pd.DataFrame):
    """Prints a quick sanity report on the DataFrame."""
    print(f"\n{'='*50}")
    print(f"  DATASET VALIDATION REPORT")
    print(f"{'='*50}")
    print(f"  Shape         : {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"  Memory Usage  : {df.memory_usage(deep=True).sum() / 1e6:.1f} MB")
    print(f"\n  Null counts (columns with any nulls):")
    nulls = df.isnull().sum()
    nulls = nulls[nulls > 0]
    if nulls.empty:
        print("    None — dataset is complete!")
    else:
        for col, cnt in nulls.items():
            print(f"    {col:<35} {cnt:>8,}  ({cnt/len(df)*100:.1f}%)")

    if "late" in df.columns:
        print(f"\n  Class Balance (target='late'):")
        vc = df["late"].value_counts()
        for k, v in vc.items():
            print(f"    {k}: {v:,}  ({v/len(df)*100:.1f}%)")
    print(f"{'='*50}\n")


def save_processed(df: pd.DataFrame, filename: str):
    """Saves a processed DataFrame to data/processed/."""
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    path = os.path.join(PROCESSED_DIR, filename)
    df.to_csv(path, index=False)
    print(f"[data_loader] Saved processed data to: {path}")


if __name__ == "__main__":
    df = load_raw_delay_dataset()
    print(df.head())
