"""
Sales Forecasting and Demand Prediction
Milestone 3 - Step 1: LSTM Sequence Creation

Reads:
    Milestone_2/train_dataset.csv
    Milestone_2/validation_dataset.csv
    Milestone_2/test_dataset.csv
    Milestone_2/feature_scaler.pkl
    Milestone_2/target_scaler.pkl

Produces:
    Milestone_3/X_train.npy,      Milestone_3/y_train.npy
    Milestone_3/X_validation.npy, Milestone_3/y_validation.npy
    Milestone_3/X_test.npy,       Milestone_3/y_test.npy
    Milestone_3/encoders.pkl
    Milestone_3/sequence_metadata.pkl
    Milestone_3/sequence_report.txt

This script ONLY builds sliding-window sequences for an LSTM.
It does NOT build, train, or evaluate any model.
It does NOT re-scale numeric features (that was already done upstream,
which is why the pre-fitted feature/target scalers are only carried
forward here as reference artifacts for the inference step).

Run:
    python 01_create_lstm_sequences.py
"""

import os
import pickle
import shutil

import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder

# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------
# Single constant controlling how many past time steps feed the LSTM.
# Change ONLY here if a different window size is needed later.
SEQUENCE_LENGTH = 28

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Milestone 2 lives in a sibling folder, same convention used by
# 01_prepare_data.py (relative path into the previous milestone folder).
IN_DIR = os.path.join(BASE_DIR, "Milestone_2")

TRAIN_PATH = os.path.join(IN_DIR, "train_dataset.csv")
VAL_PATH = os.path.join(IN_DIR, "validation_dataset.csv")
TEST_PATH = os.path.join(IN_DIR, "test_dataset.csv")
FEATURE_SCALER_PATH = os.path.join(IN_DIR, "feature_scaler.pkl")
TARGET_SCALER_PATH = os.path.join(IN_DIR, "target_scaler.pkl")

OUT_DIR = os.path.join(BASE_DIR, "Milestone_3")
REPORT_PATH = os.path.join(OUT_DIR, "sequence_report.txt")
ENCODERS_PATH = os.path.join(OUT_DIR, "encoders.pkl")
METADATA_PATH = os.path.join(OUT_DIR, "sequence_metadata.pkl")

# Columns that must be label/ordinal encoded before feeding the model.
CATEGORICAL_COLS = [
    "store_id",
    "item_category",
    "item_subcategory",
    "item_number",
    "season",
]

# Columns that must never be used as model input features.
# series_id is needed to build sequences but is NOT a feature itself.
EXCLUDE_COLS = [
    "sales",
    "log_sales",
    "target_scaled",
    "date",
    "series_id",
]

TARGET_COL = "target_scaled"
SERIES_COL = "series_id"
DATE_COL = "date"


# ------------------------------------------------------------------
# Loading
# ------------------------------------------------------------------
def load_dataset(path: str) -> pd.DataFrame:
    """Load one split (train/validation/test) with a proper date dtype."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Input file not found: {path}\n"
            "Make sure Milestone 2 has produced train/validation/test datasets."
        )

    df = pd.read_csv(path, parse_dates=[DATE_COL])

    for col in CATEGORICAL_COLS + [SERIES_COL]:
        if col in df.columns:
            df[col] = df[col].astype("category")

    return df


def load_pickle(path: str):
    """Load a pickled object, raising a clear error if missing."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Required artifact not found: {path}")
    with open(path, "rb") as f:
        return pickle.load(f)


# ------------------------------------------------------------------
# Encoding
# ------------------------------------------------------------------
def fit_categorical_encoder(train_df: pd.DataFrame) -> OrdinalEncoder:
    """
    Fit a single OrdinalEncoder across all required categorical columns,
    using ONLY the training split. Unknown categories seen later
    (validation/test/inference) are mapped to -1 instead of raising.
    """
    encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1,
        dtype=np.float32,
    )
    encoder.fit(train_df[CATEGORICAL_COLS].astype(str))
    return encoder


def apply_categorical_encoder(df: pd.DataFrame, encoder: OrdinalEncoder) -> pd.DataFrame:
    """Transform the categorical columns in place using the fitted encoder."""
    df = df.copy()
    df[CATEGORICAL_COLS] = encoder.transform(df[CATEGORICAL_COLS].astype(str))
    return df


# ------------------------------------------------------------------
# Sequence construction
# ------------------------------------------------------------------
def build_sequences(
    df: pd.DataFrame,
    feature_cols: list,
    target_col: str,
    seq_len: int,
) -> tuple:
    """
    Build sliding-window sequences per series_id.

    - Keeps chronological order inside every series.
    - Never crosses from one series into another.
    - Drops rows with missing values in feature/target columns
      (expected at the start of each series due to lag/rolling features).

    Returns X, y, dropped_rows, rows_before_drop.
    """
    rows_before_drop = len(df)

    # 1) Chronological order per series (stable sort keeps ties in place).
    df = df.sort_values([SERIES_COL, DATE_COL], kind="mergesort").reset_index(drop=True)

    # 2) Drop rows that cannot form a valid (complete) training example.
    required_cols = feature_cols + [target_col]
    valid_mask = df[required_cols].notna().all(axis=1)
    dropped_rows = int((~valid_mask).sum())
    df = df.loc[valid_mask].reset_index(drop=True)

    # 3) Convert to plain numpy once, then slice per series for speed.
    feature_values = df[feature_cols].to_numpy(dtype="float32")
    target_values = df[target_col].to_numpy(dtype="float32")

    X_list = []
    y_list = []

    # groupby(...).indices gives, per series, the row positions in df.
    # Because df is sorted by [series_id, date], each series' positions
    # are contiguous, so slicing feature_values/target_values with them
    # preserves chronological order and never mixes series.
    for _, positions in df.groupby(SERIES_COL, observed=True).indices.items():
        positions = np.sort(positions)
        n = len(positions)

        if n <= seq_len:
            # Not enough history in this series to form a full sequence.
            continue

        series_features = feature_values[positions]
        series_target = target_values[positions]

        for start in range(0, n - seq_len):
            end = start + seq_len
            X_list.append(series_features[start:end])
            y_list.append(series_target[end])

    if X_list:
        X = np.stack(X_list).astype("float32")
        y = np.array(y_list, dtype="float32")
    else:
        X = np.empty((0, seq_len, len(feature_cols)), dtype="float32")
        y = np.empty((0,), dtype="float32")

    return X, y, dropped_rows, rows_before_drop


# ------------------------------------------------------------------
# Report
# ------------------------------------------------------------------
def write_report(stats: dict, feature_cols: list) -> None:
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("MILESTONE 3 - STEP 1: LSTM SEQUENCE CREATION REPORT\n")
        f.write("=" * 60 + "\n\n")

        f.write("Input / Output\n")
        f.write("-" * 60 + "\n")
        f.write(f"Train file       : {TRAIN_PATH}\n")
        f.write(f"Validation file  : {VAL_PATH}\n")
        f.write(f"Test file        : {TEST_PATH}\n")
        f.write(f"Feature scaler   : {FEATURE_SCALER_PATH}\n")
        f.write(f"Target scaler    : {TARGET_SCALER_PATH}\n")
        f.write(f"Output directory : {OUT_DIR}\n\n")

        f.write("Sequence Configuration\n")
        f.write("-" * 60 + "\n")
        f.write(f"Sequence length (time steps) : {SEQUENCE_LENGTH}\n")
        f.write(f"Number of input features     : {len(feature_cols)}\n")
        f.write(f"Target column                : {TARGET_COL}\n\n")

        f.write("Encoded Categorical Columns\n")
        f.write("-" * 60 + "\n")
        for col in CATEGORICAL_COLS:
            f.write(f"- {col}\n")
        f.write("\n")

        f.write("Feature Columns (model input order)\n")
        f.write("-" * 60 + "\n")
        for col in feature_cols:
            f.write(f"- {col}\n")
        f.write("\n")

        f.write("Per-Split Summary\n")
        f.write("-" * 60 + "\n")
        for split_name in ["train", "validation", "test"]:
            s = stats[split_name]
            f.write(f"[{split_name}]\n")
            f.write(f"  Rows before drop        : {s['rows_before_drop']:,}\n")
            f.write(f"  Rows dropped (NaNs)     : {s['dropped_rows']:,}\n")
            f.write(f"  Sequences generated     : {s['n_sequences']:,}\n")
            f.write(f"  X shape                 : {s['X_shape']}\n")
            f.write(f"  y shape                 : {s['y_shape']}\n\n")

        f.write("Leakage / Integrity Notes\n")
        f.write("-" * 60 + "\n")
        f.write("- series_id is used only to group rows; it is never a model feature.\n")
        f.write("- Sequences never cross from one series_id into another.\n")
        f.write("- Chronological order is enforced per series before windowing.\n")
        f.write("- Categorical encoder was fit on the training split only.\n")
        f.write("- Unknown categories in validation/test/inference map to -1.\n\n")

        f.write("What was NOT done\n")
        f.write("-" * 60 + "\n")
        f.write("- No model was built.\n")
        f.write("- No training was performed.\n")
        f.write("- No evaluation was performed.\n")
        f.write("- No re-scaling of numeric features (already scaled upstream).\n")


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print("Loading datasets...")
    train_df = load_dataset(TRAIN_PATH)
    val_df = load_dataset(VAL_PATH)
    test_df = load_dataset(TEST_PATH)

    print("Loading pre-fitted scalers (carried forward for inference use only)...")
    feature_scaler = load_pickle(FEATURE_SCALER_PATH)
    target_scaler = load_pickle(TARGET_SCALER_PATH)

    # Keep copies of the scalers alongside the sequence artifacts so the
    # inference step has everything it needs in one place, without
    # touching or regenerating the original Milestone 2 files.
    shutil.copy(FEATURE_SCALER_PATH, os.path.join(OUT_DIR, "feature_scaler.pkl"))
    shutil.copy(TARGET_SCALER_PATH, os.path.join(OUT_DIR, "target_scaler.pkl"))

    # Feature columns = everything except excluded columns. This
    # naturally includes the categorical columns (they get encoded
    # in place, then used as numeric features).
    feature_cols = [c for c in train_df.columns if c not in EXCLUDE_COLS]

    print("Fitting categorical encoder on training data...")
    encoder = fit_categorical_encoder(train_df)

    print("Applying categorical encoder to all splits...")
    train_df = apply_categorical_encoder(train_df, encoder)
    val_df = apply_categorical_encoder(val_df, encoder)
    test_df = apply_categorical_encoder(test_df, encoder)

    # Save the fitted encoder now so it can be reused at inference time.
    with open(ENCODERS_PATH, "wb") as f:
        pickle.dump(
            {
                "categorical_encoder": encoder,
                "categorical_columns": CATEGORICAL_COLS,
            },
            f,
        )

    stats = {}
    arrays = {}

    for split_name, df in [
        ("train", train_df),
        ("validation", val_df),
        ("test", test_df),
    ]:
        print(f"Building sequences for '{split_name}' split...")
        X, y, dropped_rows, rows_before_drop = build_sequences(
            df, feature_cols, TARGET_COL, SEQUENCE_LENGTH
        )

        arrays[split_name] = (X, y)
        stats[split_name] = {
            "rows_before_drop": rows_before_drop,
            "dropped_rows": dropped_rows,
            "n_sequences": X.shape[0],
            "X_shape": X.shape,
            "y_shape": y.shape,
        }

    print("Saving numpy arrays...")
    np.save(os.path.join(OUT_DIR, "X_train.npy"), arrays["train"][0])
    np.save(os.path.join(OUT_DIR, "y_train.npy"), arrays["train"][1])
    np.save(os.path.join(OUT_DIR, "X_validation.npy"), arrays["validation"][0])
    np.save(os.path.join(OUT_DIR, "y_validation.npy"), arrays["validation"][1])
    np.save(os.path.join(OUT_DIR, "X_test.npy"), arrays["test"][0])
    np.save(os.path.join(OUT_DIR, "y_test.npy"), arrays["test"][1])

    # Save all metadata needed later to reproduce this exact pipeline
    # at prediction time (feature order, sequence length, etc.).
    metadata = {
        "sequence_length": SEQUENCE_LENGTH,
        "feature_columns": feature_cols,
        "categorical_columns": CATEGORICAL_COLS,
        "target_column": TARGET_COL,
        "excluded_columns": EXCLUDE_COLS,
        "n_features": len(feature_cols),
        "feature_scaler_path": "feature_scaler.pkl",
        "target_scaler_path": "target_scaler.pkl",
        "encoders_path": "encoders.pkl",
        "split_stats": stats,
    }
    with open(METADATA_PATH, "wb") as f:
        pickle.dump(metadata, f)

    write_report(stats, feature_cols)

    print("\nDone.")
    for split_name in ["train", "validation", "test"]:
        s = stats[split_name]
        print(f"\n[{split_name}]")
        print(f"  Number of sequences : {s['n_sequences']:,}")
        print(f"  Sequence length     : {SEQUENCE_LENGTH}")
        print(f"  Number of features  : {len(feature_cols)}")
        print(f"  Input shape (X)     : {s['X_shape']}")
        print(f"  Target shape (y)    : {s['y_shape']}")

    print(f"\nEncoders saved  : {ENCODERS_PATH}")
    print(f"Metadata saved  : {METADATA_PATH}")
    print(f"Report saved    : {REPORT_PATH}")


if __name__ == "__main__":
    main()
