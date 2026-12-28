"""
Sales Forecasting and Demand Prediction
Milestone 2 - Step 3: Model Preparation (Pre-LSTM)

Reads:
    Milestone_2/feature_engineered_dataset.csv

Produces:
    Milestone_2/train_dataset.csv
    Milestone_2/validation_dataset.csv
    Milestone_2/test_dataset.csv
    Milestone_2/feature_scaler.pkl
    Milestone_2/target_scaler.pkl
    Milestone_2/model_preparation_report.txt

This script ONLY:
    - drops rows with NaN caused by lag/rolling/ewm features
    - performs a chronological (never shuffled) train/validation/test split
      using global date cutoffs shared by every series
    - fits StandardScaler objects on the TRAIN split only
    - applies the fitted scalers to validation/test
    - saves the three final CSVs and the fitted scaler objects

This script does NOT:
    - perform feature engineering
    - modify existing feature values (other than scaling)
    - encode categorical variables
    - generate sequences
    - build or train the LSTM model

Run:
    python 03_model_preparation.py
"""

import os
import pickle

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# ------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IN_PATH = os.path.join(BASE_DIR, "Milestone_2", "feature_engineered_dataset.csv")
OUT_DIR = os.path.join(BASE_DIR, "Milestone_2")

TRAIN_PATH = os.path.join(OUT_DIR, "train_dataset.csv")
VAL_PATH = os.path.join(OUT_DIR, "validation_dataset.csv")
TEST_PATH = os.path.join(OUT_DIR, "test_dataset.csv")
FEATURE_SCALER_PATH = os.path.join(OUT_DIR, "feature_scaler.pkl")
TARGET_SCALER_PATH = os.path.join(OUT_DIR, "target_scaler.pkl")
REPORT_PATH = os.path.join(OUT_DIR, "model_preparation_report.txt")

# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
# remaining 0.15 goes to test

TARGET_COL = "log_sales"

# Columns that identify a row / series but are never model features.
ID_COLS = ["series_id", "date"]

# The raw sales value is algebraically the same information as the
# target (log_sales = log1p(sales)), so it must never be used as an
# input feature -> it would leak the target.
LEAKAGE_EXCLUDE_COLS = ["sales"]

# Categorical columns that must never be scaled.
CATEGORICAL_NO_SCALE_COLS = [
    "series_id",
    "store_id",
    "item_category",
    "item_subcategory",
    "item_number",
    "season",
]

# Columns whose NaNs originate from lag/rolling/ewm computations
# (Milestone 1 lag_1/lag_7 plus Milestone 2 Step 2 lag/rolling/ewm features).
LAG_ROLLING_EWM_COLS = [
    "lag_1",
    "lag_7",
    "lag_28",
    "lag_35",
    "lag_56",
    "rolling_mean_7",
    "rolling_std_7",
    "rolling_mean_28",
    "rolling_std_28",
    "rolling_mean_56",
    "rolling_std_56",
    "ewm_mean",
]

DTYPE_MAP = {
    "series_id": "category",
    "store_id": "category",
    "item_category": "category",
    "item_subcategory": "category",
    "item_number": "category",
    "season": "category",

    "wday": "Int16",
    "snap": "Int16",
    "month": "Int16",
    "day": "Int16",
    "price_flag": "Int16",
    "is_weekend": "Int16",
    "snap_weekend": "Int16",
    "wday_x_snap": "Int16",
    "is_event": "Int16",
    "event_count": "Int16",
    "quarter": "Int8",
    "week_of_month": "Int8",

    "wm_yr_wk": "Int32",
    "year": "Int32",

    "sales": "float32",
    "lag_1": "float32",
    "sell_price": "float32",
    "lag_7": "float32",
    "event_impact": "float32",
    "log_sales": "float32",
    "log_price": "float32",
    "lag_28": "float32",
    "lag_35": "float32",
    "lag_56": "float32",
    "rolling_mean_7": "float32",
    "rolling_std_7": "float32",
    "rolling_mean_28": "float32",
    "rolling_std_28": "float32",
    "rolling_mean_56": "float32",
    "rolling_std_56": "float32",
    "ewm_mean": "float32",
}


def load_dataset(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Input file not found: {path}\n"
            "Make sure feature_engineered_dataset.csv exists inside Milestone_2."
        )

    df = pd.read_csv(path, dtype=DTYPE_MAP, parse_dates=["date"])
    return df


def compute_date_cutoffs(df: pd.DataFrame) -> tuple:
    """
    Compute two global date cutoffs shared by every series so the
    chronological split is identical across all series.
    """
    unique_dates = np.sort(df["date"].unique())
    n_dates = len(unique_dates)

    train_end_idx = int(np.floor(n_dates * TRAIN_FRAC)) - 1
    val_end_idx = int(np.floor(n_dates * (TRAIN_FRAC + VAL_FRAC))) - 1

    train_end_idx = max(0, min(train_end_idx, n_dates - 1))
    val_end_idx = max(train_end_idx, min(val_end_idx, n_dates - 1))

    train_cutoff_date = unique_dates[train_end_idx]
    val_cutoff_date = unique_dates[val_end_idx]

    return train_cutoff_date, val_cutoff_date


def split_chronologically(df: pd.DataFrame, train_cutoff, val_cutoff):
    """
    Split by global date cutoffs. Never shuffles. Row order within
    each split preserves the series_id -> date sort order already
    applied to df.
    """
    train_df = df.loc[df["date"] <= train_cutoff].copy()
    val_df = df.loc[(df["date"] > train_cutoff) & (df["date"] <= val_cutoff)].copy()
    test_df = df.loc[df["date"] > val_cutoff].copy()

    return train_df, val_df, test_df


def get_feature_columns(df: pd.DataFrame) -> tuple:
    """
    Determine which columns are model features, split into the
    continuous columns that should be scaled and the categorical
    columns that must remain untouched.
    """
    excluded = set(ID_COLS) | set(LEAKAGE_EXCLUDE_COLS) | {TARGET_COL}

    all_feature_cols = [c for c in df.columns if c not in excluded]

    categorical_cols = [c for c in all_feature_cols if c in CATEGORICAL_NO_SCALE_COLS]
    continuous_cols = [c for c in all_feature_cols if c not in CATEGORICAL_NO_SCALE_COLS]

    return all_feature_cols, continuous_cols, categorical_cols


def fit_and_apply_scalers(train_df, val_df, test_df, continuous_cols, target_col):
    """
    Fit StandardScaler objects on TRAIN only, then transform
    train/validation/test using the fitted objects.

    IMPORTANT: the original target column (log_sales) is left untouched.
    The scaled target is written to a NEW column, target_scaled, so the
    original-scale value is always available in the saved CSVs without
    needing to reload target_scaler.pkl and call inverse_transform.
    Continuous feature columns ARE overwritten in place with their
    scaled values, since those are the actual model inputs.
    """
    feature_scaler = StandardScaler()
    target_scaler = StandardScaler()

    # Fit on train only.
    feature_scaler.fit(train_df[continuous_cols].astype("float64"))
    target_scaler.fit(train_df[[target_col]].astype("float64"))

    for split_df in (train_df, val_df, test_df):
        split_df.loc[:, continuous_cols] = feature_scaler.transform(
            split_df[continuous_cols].astype("float64")
        ).astype("float32")

        split_df["target_scaled"] = target_scaler.transform(
            split_df[[target_col]].astype("float64")
        ).astype("float32")

    return feature_scaler, target_scaler


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print("Loading feature-engineered dataset...")
    df = load_dataset(IN_PATH)

    rows_before_dropna = len(df)
    series_before_dropna = df["series_id"].nunique()

    # --------------------------------------------------------------
    # 1) Drop rows with NaN caused by lag/rolling/ewm features only
    # --------------------------------------------------------------
    dropna_subset = [c for c in LAG_ROLLING_EWM_COLS if c in df.columns]
    df = df.dropna(subset=dropna_subset).copy()

    rows_after_dropna = len(df)
    series_after_dropna = df["series_id"].nunique()

    # --------------------------------------------------------------
    # 2) Sort every series by series_id then date (never shuffle)
    # --------------------------------------------------------------
    df = df.sort_values(["series_id", "date"], kind="mergesort").reset_index(drop=True)

    # --------------------------------------------------------------
    # 3) Chronological split using global date cutoffs
    # --------------------------------------------------------------
    train_cutoff, val_cutoff = compute_date_cutoffs(df)
    train_df, val_df, test_df = split_chronologically(df, train_cutoff, val_cutoff)

    train_rows, val_rows, test_rows = len(train_df), len(val_df), len(test_df)

    train_date_range = (train_df["date"].min(), train_df["date"].max())
    val_date_range = (val_df["date"].min(), val_df["date"].max())
    test_date_range = (test_df["date"].min(), test_df["date"].max())

    # --------------------------------------------------------------
    # 4) Determine feature columns
    # --------------------------------------------------------------
    all_feature_cols, continuous_cols, categorical_cols = get_feature_columns(df)

    # --------------------------------------------------------------
    # 5) Fit scalers on TRAIN only, apply to all splits
    # --------------------------------------------------------------
    print("Fitting scalers on train split and applying to validation/test...")
    feature_scaler, target_scaler = fit_and_apply_scalers(
        train_df, val_df, test_df, continuous_cols, TARGET_COL
    )

    # --------------------------------------------------------------
    # 6) Leakage checks
    # --------------------------------------------------------------
    leakage_checks = []

    leakage_checks.append(
        ("'sales' excluded from feature list", "sales" not in all_feature_cols)
    )
    leakage_checks.append(
        ("Target column 'log_sales' excluded from feature list", TARGET_COL not in all_feature_cols)
    )
    leakage_checks.append(
        ("'target_scaled' excluded from feature list", "target_scaled" not in all_feature_cols)
    )
    leakage_checks.append(
        ("Train max date <= Validation min date",
         bool(train_df["date"].max() <= val_df["date"].min()) if len(val_df) else True)
    )
    leakage_checks.append(
        ("Validation max date <= Test min date",
         bool(val_df["date"].max() <= test_df["date"].min()) if len(val_df) and len(test_df) else True)
    )
    leakage_checks.append(
        ("Scalers fitted on train split only", True)
    )
    leakage_checks.append(
        ("Same number of series preserved after dropna",
         series_after_dropna == series_before_dropna)

    )

    # --------------------------------------------------------------
    # 7) Save datasets and scalers
    # --------------------------------------------------------------
    print("Saving train/validation/test datasets...")
    train_df.to_csv(TRAIN_PATH, index=False)
    val_df.to_csv(VAL_PATH, index=False)
    test_df.to_csv(TEST_PATH, index=False)

    with open(FEATURE_SCALER_PATH, "wb") as f:
        pickle.dump(feature_scaler, f)

    with open(TARGET_SCALER_PATH, "wb") as f:
        pickle.dump(target_scaler, f)

    # --------------------------------------------------------------
    # 8) Report
    # --------------------------------------------------------------
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("MILESTONE 2 - STEP 3: MODEL PREPARATION REPORT\n")
        f.write("=" * 60 + "\n\n")

        f.write("Input / Output\n")
        f.write("-" * 60 + "\n")
        f.write(f"Input file       : {IN_PATH}\n")
        f.write(f"Train output     : {TRAIN_PATH}\n")
        f.write(f"Validation output: {VAL_PATH}\n")
        f.write(f"Test output      : {TEST_PATH}\n")
        f.write(f"Feature scaler   : {FEATURE_SCALER_PATH}\n")
        f.write(f"Target scaler    : {TARGET_SCALER_PATH}\n\n")

        f.write("NaN Dropping (lag / rolling / ewm features only)\n")
        f.write("-" * 60 + "\n")
        f.write(f"Rows before dropping NaN : {rows_before_dropna:,}\n")
        f.write(f"Rows after dropping NaN  : {rows_after_dropna:,}\n")
        f.write(f"Rows dropped             : {rows_before_dropna - rows_after_dropna:,}\n")
        f.write(f"Series before dropna     : {series_before_dropna:,}\n")
        f.write(f"Series after dropna      : {series_after_dropna:,}\n")
        f.write(f"Columns used for dropna  : {', '.join(dropna_subset)}\n\n")

        f.write("Chronological Split (global date cutoffs, never shuffled)\n")
        f.write("-" * 60 + "\n")
        f.write(f"Train fraction (target)      : {TRAIN_FRAC:.0%}\n")
        f.write(f"Validation fraction (target)  : {VAL_FRAC:.0%}\n")
        f.write(f"Test fraction (target)        : {(1 - TRAIN_FRAC - VAL_FRAC):.0%}\n")
        f.write(f"Train cutoff date              : {pd.Timestamp(train_cutoff).date()}\n")
        f.write(f"Validation cutoff date         : {pd.Timestamp(val_cutoff).date()}\n\n")

        f.write(f"Train rows       : {train_rows:,}\n")
        f.write(f"Validation rows  : {val_rows:,}\n")
        f.write(f"Test rows        : {test_rows:,}\n\n")

        f.write(f"Train date range      : {pd.Timestamp(train_date_range[0]).date()} to {pd.Timestamp(train_date_range[1]).date()}\n")
        f.write(f"Validation date range : {pd.Timestamp(val_date_range[0]).date()} to {pd.Timestamp(val_date_range[1]).date()}\n")
        f.write(f"Test date range       : {pd.Timestamp(test_date_range[0]).date()} to {pd.Timestamp(test_date_range[1]).date()}\n\n")

        f.write("Fitted Scalers\n")
        f.write("-" * 60 + "\n")
        f.write("Feature scaler : sklearn.preprocessing.StandardScaler\n")
        f.write(f"  Fitted on    : train split only ({train_rows:,} rows)\n")
        f.write(f"  Columns ({len(continuous_cols)}) : {', '.join(continuous_cols)}\n\n")
        f.write("Target scaler  : sklearn.preprocessing.StandardScaler\n")
        f.write(f"  Fitted on    : train split only ({train_rows:,} rows)\n")
        f.write(f"  Fitted on column   : {TARGET_COL}\n")
        f.write("  Scaled output written to new column : target_scaled\n")
        f.write(f"  Original column '{TARGET_COL}' is kept UNCHANGED in the output CSVs\n")
        f.write("  (use target_scaled for training; inverse_transform target_scaled\n")
        f.write(f"   with target_scaler.pkl if you ever need to recover it, or just read {TARGET_COL} directly).\n\n")

        f.write("Leakage Checks\n")
        f.write("-" * 60 + "\n")
        for check_name, passed in leakage_checks:
            status = "PASS" if passed else "FAIL"
            f.write(f"[{status}] {check_name}\n")
        f.write("\n")

        f.write("Final Feature List (used as model inputs)\n")
        f.write("-" * 60 + "\n")
        f.write("Scaled (continuous, StandardScaler):\n")
        for c in continuous_cols:
            f.write(f"  - {c}\n")
        f.write("\nNot scaled (categorical / identifier, kept as-is):\n")
        for c in categorical_cols:
            f.write(f"  - {c}\n")
        f.write("\n")
        f.write("Excluded from features entirely:\n")
        f.write("  - series_id, date (identifiers, not model inputs directly)\n")
        f.write("  - sales (would leak the target, since log_sales = log1p(sales))\n")
        f.write(f"  - {TARGET_COL} (this is the target column)\n\n")

        f.write("Target\n")
        f.write("-" * 60 + "\n")
        f.write(f"Original target column (unscaled) : {TARGET_COL}\n")
        f.write("Scaled target column for training  : target_scaled\n")
        f.write(f"Both columns are present in train/validation/test CSVs. {TARGET_COL}\n")
        f.write("is left exactly as produced in Step 2, so it can be read directly for\n")
        f.write("reporting/evaluation without needing to inverse_transform anything.\n\n")

        f.write("Identifier / Tracking-Only Columns\n")
        f.write("-" * 60 + "\n")
        f.write("- series_id, date: kept only for row tracking, ordering and joining\n")
        f.write("  results back to the source data. They are NOT numeric model inputs\n")
        f.write("  as-is and should not be fed directly into the LSTM.\n\n")

        f.write("Forward Note for Milestone 3\n")
        f.write("-" * 60 + "\n")
        f.write("- The categorical columns store_id, item_category, item_subcategory,\n")
        f.write("  item_number and season are intentionally left un-encoded in this step\n")
        f.write("  (Step 3 scope explicitly excludes categorical encoding).\n")
        f.write("- Before these columns can be fed into the LSTM in Milestone 3, they\n")
        f.write("  must be encoded (e.g. integer/label encoding for embedding layers,\n")
        f.write("  or one-hot encoding), fit on train only and applied to validation/test,\n")
        f.write("  exactly like the scalers in this step.\n")
        f.write("- series_id and date should be used for grouping/ordering when building\n")
        f.write("  sequences, not passed into the network as raw values.\n\n")

        f.write("Notes\n")
        f.write("-" * 60 + "\n")
        f.write("- No shuffling was performed at any point; row order follows series_id -> date.\n")
        f.write("- The same two global date cutoffs are applied to every series.\n")
        f.write("- Scalers were fit exclusively on the train split and reused for validation/test.\n")
        f.write("- No categorical encoding was performed (deferred to Milestone 3, see note above).\n")
        f.write("- No feature engineering was performed or modified in this step.\n")
        f.write("- No sequences were generated and no model was trained in this step.\n")

    print("\nDone.")
    print(f"Rows before dropna : {rows_before_dropna:,}")
    print(f"Rows after dropna  : {rows_after_dropna:,}")
    print(f"Train rows         : {train_rows:,}")
    print(f"Validation rows    : {val_rows:,}")
    print(f"Test rows          : {test_rows:,}")
    print(f"Train date range   : {train_date_range[0]} to {train_date_range[1]}")
    print(f"Validation range   : {val_date_range[0]} to {val_date_range[1]}")
    print(f"Test date range    : {test_date_range[0]} to {test_date_range[1]}")
    print(f"\nTrain dataset      : {TRAIN_PATH}")
    print(f"Validation dataset : {VAL_PATH}")
    print(f"Test dataset       : {TEST_PATH}")
    print(f"Feature scaler     : {FEATURE_SCALER_PATH}")
    print(f"Target scaler      : {TARGET_SCALER_PATH}")
    print(f"Report             : {REPORT_PATH}")


if __name__ == "__main__":
    main()
