"""
Sales Forecasting and Demand Prediction
Milestone 2 - Step 1: Data Preparation (Pre Feature Engineering)

Reads:
    Milestone_1/clean_dataset.csv

Produces:
    Milestone_2/prepared_dataset.csv
    Milestone_2/preparation_report.txt

This script ONLY organizes and validates the data.
It does NOT perform feature engineering, encoding, scaling, splitting,
or sequence generation.

Run:
    python 01_prepare_data.py
"""

import os
import pandas as pd

# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IN_PATH = os.path.join(BASE_DIR, "Milestone_1", "clean_dataset.csv")

OUT_DIR = os.path.join(BASE_DIR, "Milestone_2")
OUT_PATH = os.path.join(OUT_DIR, "prepared_dataset.csv")
REPORT_PATH = os.path.join(OUT_DIR, "preparation_report.txt")

CHUNK_SIZE = 1_000_000

ID_COLS = ["store_id", "item_category", "item_subcategory", "item_number"]

DTYPE_MAP = {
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


def build_series_id(chunk: pd.DataFrame) -> pd.Series:
    """
    Create a deterministic ID for each store-item time series.

    Same store_id + item_category + item_subcategory + item_number
    will always generate the same series_id.
    """
    return (
        chunk["store_id"].astype(str) + "_"
        + chunk["item_category"].astype(str) + "_"
        + chunk["item_subcategory"].astype(str) + "_"
        + chunk["item_number"].astype(str)
    )


def update_series_stats(series_counts: dict, series_values: pd.Series) -> None:
    """Accumulate row counts per series_id in a memory-safe way."""
    counts = series_values.value_counts()
    for series_id, count in counts.items():
        series_counts[series_id] = series_counts.get(series_id, 0) + int(count)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    if not os.path.exists(IN_PATH):
        raise FileNotFoundError(
            f"Input file not found: {IN_PATH}\n"
            "Make sure you run this script from the project root folder, "
            "where Milestone_1/clean_dataset.csv exists."
        )

    if os.path.exists(OUT_PATH):
        os.remove(OUT_PATH)

    total_rows_read = 0
    total_rows_written = 0
    invalid_dates = 0

    first_date = None
    last_date = None

    duplicate_series_date_sequential = 0
    chronological_issues = 0
    series_order_issues = 0

    previous_series_id = None
    previous_date = None

    series_counts = {}

    first_write = True

    reader = pd.read_csv(IN_PATH, dtype=DTYPE_MAP, chunksize=CHUNK_SIZE)

    for chunk_idx, chunk in enumerate(reader, start=1):
        print(f"Processing chunk {chunk_idx}...")

        total_rows_read += len(chunk)

        # --------------------------------------------------------------
        # 1) Create and validate date column
        # --------------------------------------------------------------
        dates = pd.to_datetime(
            {
                "year": chunk["year"],
                "month": chunk["month"],
                "day": chunk["day"],
            },
            errors="coerce",
        )

        invalid_mask = dates.isna()
        invalid_dates += int(invalid_mask.sum())

        if invalid_mask.any():
            chunk = chunk.loc[~invalid_mask].copy()
            dates = dates.loc[~invalid_mask]
        else:
            chunk = chunk.copy()

        chunk["date"] = dates.dt.strftime("%Y-%m-%d")

        # --------------------------------------------------------------
        # 2) Create series_id
        # --------------------------------------------------------------
        chunk["series_id"] = build_series_id(chunk)

        # Put series_id and date first
        remaining_cols = [c for c in chunk.columns if c not in ["series_id", "date"]]
        chunk = chunk[["series_id", "date"] + remaining_cols]

        # --------------------------------------------------------------
        # 3) Lightweight validation without expensive global sorting
        # --------------------------------------------------------------
        update_series_stats(series_counts, chunk["series_id"])

        # Check sequential duplicates/order issues based on the current file order.
        # This does not sort the file. It only reports if the existing order has issues.
        for series_id, date_str in zip(chunk["series_id"], chunk["date"]):
            if previous_series_id == series_id:
                if date_str == previous_date:
                    duplicate_series_date_sequential += 1
                elif date_str < previous_date:
                    chronological_issues += 1
            elif previous_series_id is not None:
                if series_id < previous_series_id:
                    series_order_issues += 1

            previous_series_id = series_id
            previous_date = date_str

        chunk_first_date = chunk["date"].min()
        chunk_last_date = chunk["date"].max()

        if first_date is None or chunk_first_date < first_date:
            first_date = chunk_first_date
        if last_date is None or chunk_last_date > last_date:
            last_date = chunk_last_date

        # --------------------------------------------------------------
        # 4) Save directly without global external sorting
        # --------------------------------------------------------------
        chunk.to_csv(
            OUT_PATH,
            mode="w" if first_write else "a",
            header=first_write,
            index=False,
        )

        first_write = False
        total_rows_written += len(chunk)

    total_series = len(series_counts)
    avg_obs_per_series = total_rows_written / total_series if total_series > 0 else 0
    min_obs_per_series = min(series_counts.values()) if series_counts else 0
    max_obs_per_series = max(series_counts.values()) if series_counts else 0

    # --------------------------------------------------------------
    # Report
    # --------------------------------------------------------------
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("MILESTONE 2 - STEP 1: DATA PREPARATION REPORT\n")
        f.write("=" * 60 + "\n\n")

        f.write("Input / Output\n")
        f.write("-" * 60 + "\n")
        f.write(f"Input file  : {IN_PATH}\n")
        f.write(f"Output file : {OUT_PATH}\n\n")

        f.write("Basic Statistics\n")
        f.write("-" * 60 + "\n")
        f.write(f"Rows read                    : {total_rows_read:,}\n")
        f.write(f"Rows written                 : {total_rows_written:,}\n")
        f.write(f"Invalid dates dropped         : {invalid_dates:,}\n")
        f.write(f"Total series                 : {total_series:,}\n")
        f.write(f"Average observations/series  : {avg_obs_per_series:.2f}\n")
        f.write(f"Minimum observations/series  : {min_obs_per_series:,}\n")
        f.write(f"Maximum observations/series  : {max_obs_per_series:,}\n")
        f.write(f"First date                   : {first_date}\n")
        f.write(f"Last date                    : {last_date}\n\n")

        f.write("Validation Summary\n")
        f.write("-" * 60 + "\n")
        f.write(
            "Duplicate (series_id, date) pairs detected sequentially : "
            f"{duplicate_series_date_sequential:,}\n"
        )
        f.write(
            "Chronological issues inside same series detected         : "
            f"{chronological_issues:,}\n"
        )
        f.write(
            "Series order issues detected sequentially                : "
            f"{series_order_issues:,}\n\n"
        )

        f.write("Notes\n")
        f.write("-" * 60 + "\n")
        f.write("- Created date from year/month/day and dropped invalid calendar dates.\n")
        f.write("- Created series_id from store_id, item_category, item_subcategory, item_number.\n")
        f.write("- No global sorting was performed to avoid a very slow 45M-row external sort.\n")
        f.write("- This script preserves the current row order from clean_dataset.csv.\n")
        f.write("- If validation reports many order issues, sorting should be handled later on the selected modeling subset.\n")
        f.write("- No feature engineering was performed in this step.\n")

    print("\nDone.")
    print(f"Rows read                         : {total_rows_read:,}")
    print(f"Rows written                      : {total_rows_written:,}")
    print(f"Invalid dates dropped             : {invalid_dates:,}")
    print(f"Total series                      : {total_series:,}")
    print(f"Average observations per series   : {avg_obs_per_series:.2f}")
    print(f"Date range                        : {first_date} to {last_date}")
    print(f"Duplicate (series_id, date)       : {duplicate_series_date_sequential:,}")
    print(f"Chronological issues              : {chronological_issues:,}")
    print(f"Series order issues               : {series_order_issues:,}")
    print(f"\nPrepared dataset : {OUT_PATH}")
    print(f"Report           : {REPORT_PATH}")


if __name__ == "__main__":
    main()
