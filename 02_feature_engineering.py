"""
Sales Forecasting and Demand Prediction
Milestone 2 - Step 2: Feature Engineering

Reads:
    Milestone_2/prepared_dataset.csv

Produces:
    Milestone_2/feature_engineered_dataset.csv
    Milestone_2/feature_engineering_report.txt

This script performs Feature Engineering only.

Important practical decision:
-----------------------------
The full prepared dataset has about 45M rows. Computing lag/rolling/ewm
features for all rows in memory is not safe on a 16GB RAM machine.

So this script first selects the TOP_N_SERIES by total sales using a
chunked pass, then performs feature engineering only on those selected
series. This is the correct practical approach for the next LSTM step.

No train/validation/test split, scaling, encoding, or sequence generation
is performed here.

Run:
    python 02_feature_engineering.py
"""

import os
import numpy as np
import pandas as pd

# ------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IN_PATH = os.path.join(BASE_DIR, "Milestone_2", "prepared_dataset.csv")
OUT_DIR = os.path.join(BASE_DIR, "Milestone_2")
OUT_PATH = os.path.join(OUT_DIR, "feature_engineered_dataset.csv")
REPORT_PATH = os.path.join(OUT_DIR, "feature_engineering_report.txt")

# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------
CHUNK_SIZE = 1_000_000

# Change this later if your laptop can handle more.
TOP_N_SERIES = 5000

EWM_SPAN = 7

DTYPE_MAP = {
    "series_id": "category",
    "store_id": "category",
    "item_category": "category",
    "item_subcategory": "category",
    "item_number": "category",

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

    "wm_yr_wk": "Int32",
    "year": "Int32",

    "sales": "float32",
    "lag_1": "float32",
    "sell_price": "float32",
    "lag_7": "float32",
    "event_impact": "float32",
}

CREATED_FEATURES = [
    "quarter",
    "season",
    "week_of_month",
    "log_sales",
    "log_price",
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


def month_to_season(month: pd.Series) -> pd.Series:
    """Convert month number to season."""
    return month.map({
        12: "Winter", 1: "Winter", 2: "Winter",
        3: "Spring", 4: "Spring", 5: "Spring",
        6: "Summer", 7: "Summer", 8: "Summer",
        9: "Autumn", 10: "Autumn", 11: "Autumn",
    }).astype("category")


def get_top_series(input_path: str, top_n: int) -> list:
    """
    Select top series by total sales using chunk processing.

    This avoids loading the full 45M-row dataset into memory.
    """
    print(f"Pass 1: selecting top {top_n} series by total sales...")

    sales_by_series = {}

    reader = pd.read_csv(
        input_path,
        usecols=["series_id", "sales"],
        dtype={"series_id": "category", "sales": "float32"},
        chunksize=CHUNK_SIZE,
    )

    for chunk_idx, chunk in enumerate(reader, start=1):
        print(f"  scanning chunk {chunk_idx}...")

        grouped = chunk.groupby("series_id", observed=True)["sales"].sum()

        for series_id, total_sales in grouped.items():
            series_id = str(series_id)
            sales_by_series[series_id] = sales_by_series.get(series_id, 0.0) + float(total_sales)

    top_series = sorted(
        sales_by_series,
        key=sales_by_series.get,
        reverse=True
    )[:top_n]

    return top_series


def load_selected_series(input_path: str, selected_series: set) -> pd.DataFrame:
    """
    Load rows belonging only to the selected top series.
    """
    print("Pass 2: loading selected top series rows...")

    frames = []
    total_rows_read = 0
    selected_rows = 0

    reader = pd.read_csv(
        input_path,
        dtype=DTYPE_MAP,
        parse_dates=["date"],
        chunksize=CHUNK_SIZE,
    )

    for chunk_idx, chunk in enumerate(reader, start=1):
        print(f"  loading chunk {chunk_idx}...")

        total_rows_read += len(chunk)

        # category -> str for reliable isin against selected_series set
        mask = chunk["series_id"].astype(str).isin(selected_series)
        filtered = chunk.loc[mask].copy()

        selected_rows += len(filtered)

        if len(filtered) > 0:
            frames.append(filtered)

    if not frames:
        raise ValueError("No rows found for selected top series. Check series_id values.")

    df = pd.concat(frames, ignore_index=True)

    print(f"  total rows read     : {total_rows_read:,}")
    print(f"  selected rows loaded: {selected_rows:,}")

    return df


def add_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Add all required Milestone 2 Step 2 features.

    All lag/rolling/ewm features are computed per series_id.
    Rolling and EWM are calculated on shifted sales to avoid leakage.
    """
    print("Pass 3: computing feature engineering...")

    # Ensure correct chronological order inside every series.
    df = df.sort_values(["series_id", "date"], kind="mergesort").reset_index(drop=True)

    # -----------------------------
    # Time features
    # -----------------------------
    df["quarter"] = df["date"].dt.quarter.astype("Int8")
    df["season"] = month_to_season(df["date"].dt.month)
    df["week_of_month"] = (((df["date"].dt.day - 1) // 7) + 1).astype("Int8")

    # -----------------------------
    # Transform features
    # -----------------------------
    df["log_sales"] = np.log1p(df["sales"]).astype("float32")
    df["log_price"] = np.log1p(df["sell_price"]).astype("float32")

    # -----------------------------
    # Lag features
    # -----------------------------
    grouped_sales = df.groupby("series_id", observed=True)["sales"]

    df["lag_28"] = grouped_sales.shift(28).astype("float32")
    df["lag_35"] = grouped_sales.shift(35).astype("float32")
    df["lag_56"] = grouped_sales.shift(56).astype("float32")

    # -----------------------------
    # Rolling features
    # shift(1) prevents current-day leakage.
    # -----------------------------
    shifted_sales = grouped_sales.shift(1)

    df["rolling_mean_7"] = (
        shifted_sales
        .groupby(df["series_id"], observed=True)
        .rolling(window=7, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
        .astype("float32")
    )

    df["rolling_std_7"] = (
        shifted_sales
        .groupby(df["series_id"], observed=True)
        .rolling(window=7, min_periods=2)
        .std()
        .reset_index(level=0, drop=True)
        .astype("float32")
    )

    df["rolling_mean_28"] = (
        shifted_sales
        .groupby(df["series_id"], observed=True)
        .rolling(window=28, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
        .astype("float32")
    )

    df["rolling_std_28"] = (
        shifted_sales
        .groupby(df["series_id"], observed=True)
        .rolling(window=28, min_periods=2)
        .std()
        .reset_index(level=0, drop=True)
        .astype("float32")
    )

    df["rolling_mean_56"] = (
        shifted_sales
        .groupby(df["series_id"], observed=True)
        .rolling(window=56, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
        .astype("float32")
    )

    df["rolling_std_56"] = (
        shifted_sales
        .groupby(df["series_id"], observed=True)
        .rolling(window=56, min_periods=2)
        .std()
        .reset_index(level=0, drop=True)
        .astype("float32")
    )

    # -----------------------------
    # EWM feature
    # also based on shifted sales.
    # -----------------------------
    df["ewm_mean"] = (
        shifted_sales
        .groupby(df["series_id"], observed=True)
        .transform(lambda s: s.ewm(span=EWM_SPAN, min_periods=1).mean())
        .astype("float32")
    )

    missing_by_feature = df[CREATED_FEATURES].isna().sum()

    return df, missing_by_feature


def write_report(
    total_rows_output: int,
    total_series_output: int,
    final_column_count: int,
    missing_by_feature: pd.Series,
    selected_series_count: int,
) -> None:
    """Write feature engineering summary report."""
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("MILESTONE 2 - STEP 2: FEATURE ENGINEERING REPORT\n")
        f.write("=" * 60 + "\n\n")

        f.write("Input / Output\n")
        f.write("-" * 60 + "\n")
        f.write(f"Input file  : {IN_PATH}\n")
        f.write(f"Output file : {OUT_PATH}\n\n")

        f.write("Practical Modeling Decision\n")
        f.write("-" * 60 + "\n")
        f.write(f"Selected top series count : {selected_series_count:,}\n")
        f.write("Reason: computing lag/rolling features for all 45M rows is too heavy for 16GB RAM.\n")
        f.write("The selected top series are the highest-demand series by total sales.\n")
        f.write("This creates a realistic modeling dataset for the upcoming LSTM step.\n\n")

        f.write("Created Features\n")
        f.write("-" * 60 + "\n")
        for feat in CREATED_FEATURES:
            f.write(f"- {feat}\n")
        f.write("\n")

        f.write("Output Summary\n")
        f.write("-" * 60 + "\n")
        f.write(f"Total rows in feature-engineered dataset : {total_rows_output:,}\n")
        f.write(f"Total series in output                   : {total_series_output:,}\n")
        f.write(f"Final column count                       : {final_column_count:,}\n\n")

        f.write("Missing Values Introduced by Engineered Features\n")
        f.write("-" * 60 + "\n")
        for feat in CREATED_FEATURES:
            f.write(f"{feat:<20}: {int(missing_by_feature.get(feat, 0)):,}\n")
        f.write("\n")
        f.write("Note: missing values in lag/rolling/ewm columns are expected at the start of each series.\n")
        f.write("They are not dropped here. Handling them belongs to the modeling preparation step.\n\n")

        f.write("Leakage Control\n")
        f.write("-" * 60 + "\n")
        f.write("- Lag features use previous values only.\n")
        f.write("- Rolling features are computed on shifted sales.\n")
        f.write("- EWM feature is computed on shifted sales.\n")
        f.write("- No current-day or future sales are used in lag/rolling/ewm features.\n\n")

        f.write("What was NOT done\n")
        f.write("-" * 60 + "\n")
        f.write("- No train/validation/test split.\n")
        f.write("- No scaling.\n")
        f.write("- No encoding.\n")
        f.write("- No sequence generation.\n")
        f.write("- No LSTM preprocessing.\n")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    if not os.path.exists(IN_PATH):
        raise FileNotFoundError(
            f"Input file not found: {IN_PATH}\n"
            "Make sure prepared_dataset.csv exists inside Milestone_2."
        )

    if os.path.exists(OUT_PATH):
        os.remove(OUT_PATH)

    top_series = get_top_series(IN_PATH, TOP_N_SERIES)
    top_series_set = set(top_series)

    df = load_selected_series(IN_PATH, top_series_set)

    df, missing_by_feature = add_features(df)

    print("Saving feature-engineered dataset...")
    df.to_csv(OUT_PATH, index=False)

    write_report(
        total_rows_output=len(df),
        total_series_output=df["series_id"].nunique(),
        final_column_count=df.shape[1],
        missing_by_feature=missing_by_feature,
        selected_series_count=TOP_N_SERIES,
    )

    print("\nDone.")
    print(f"Rows saved        : {len(df):,}")
    print(f"Series saved      : {df['series_id'].nunique():,}")
    print(f"Final columns     : {df.shape[1]}")
    print(f"Output dataset    : {OUT_PATH}")
    print(f"Report            : {REPORT_PATH}")


if __name__ == "__main__":
    main()
