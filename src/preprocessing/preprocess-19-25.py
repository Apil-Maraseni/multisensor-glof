"""Extract and validate the 2019-2025 period from the updated master dataset.

Run from any directory:
    python src/preprocessing/preprocess-19-25.py

The script preserves lake-month rows even when sensor values are missing.
"""

from pathlib import Path

import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

INPUT_FILE = PROCESSED_DIR / "master_merged_updated.csv"
OUTPUT_FILE = PROCESSED_DIR / "master_merged_updated_2019_2025.csv"

START_YEAR = 2019
END_YEAR = 2025
EXPECTED_LAKE_COUNT = 494
MONTHS_PER_LAKE = (END_YEAR - START_YEAR + 1) * 12
KEY_COLUMNS = ["GL_ID", "date", "year", "month"]


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input master dataset not found: {INPUT_FILE}")

    df = pd.read_csv(INPUT_FILE, dtype={"GL_ID": "string"})

    missing_columns = [column for column in KEY_COLUMNS if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Input dataset is missing key columns: {missing_columns}")

    if df[KEY_COLUMNS].isna().any().any():
        raise ValueError("Input dataset contains null values in its master key.")

    df["GL_ID"] = df["GL_ID"].str.strip()
    if df["GL_ID"].eq("").any():
        raise ValueError("Input dataset contains empty GL_ID values.")

    if df.duplicated(KEY_COLUMNS).any():
        duplicate_count = int(df.duplicated(KEY_COLUMNS, keep=False).sum())
        raise ValueError(
            f"Input dataset has {duplicate_count:,} rows with duplicate master keys."
        )

    parsed_dates = pd.to_datetime(df["date"], format="%Y-%m", errors="coerce")
    if parsed_dates.isna().any():
        raise ValueError("Input dataset contains invalid dates; expected YYYY-MM.")

    years = pd.to_numeric(df["year"], errors="coerce")
    months = pd.to_numeric(df["month"], errors="coerce")
    inconsistent_dates = (
        years.ne(parsed_dates.dt.year) | months.ne(parsed_dates.dt.month)
    )
    if inconsistent_dates.any():
        raise ValueError(
            f"Input has {int(inconsistent_dates.sum()):,} rows where year/month "
            "does not match date."
        )

    period_mask = parsed_dates.dt.year.between(START_YEAR, END_YEAR)
    result = df.loc[period_mask].copy()
    result["_sort_date"] = parsed_dates.loc[period_mask]
    result = (
        result.sort_values(["GL_ID", "_sort_date"])
        .drop(columns="_sort_date")
        .reset_index(drop=True)
    )

    lake_count = int(result["GL_ID"].nunique())
    expected_row_count = lake_count * MONTHS_PER_LAKE
    if lake_count != EXPECTED_LAKE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_LAKE_COUNT} lakes in the filtered data, "
            f"found {lake_count}."
        )

    if len(result) != expected_row_count:
        raise ValueError(
            f"Expected {expected_row_count:,} rows "
            f"({lake_count} lakes x {MONTHS_PER_LAKE} months), "
            f"found {len(result):,}."
        )

    row_counts = result.groupby("GL_ID").size()
    if not row_counts.eq(MONTHS_PER_LAKE).all():
        incomplete = row_counts[row_counts.ne(MONTHS_PER_LAKE)]
        raise ValueError(
            f"{len(incomplete)} lakes do not have {MONTHS_PER_LAKE} rows:\n"
            f"{incomplete.head(20)}"
        )

    expected_dates = pd.period_range(
        f"{START_YEAR}-01",
        f"{END_YEAR}-12",
        freq="M",
    )
    expected_date_values = set(expected_dates.astype(str))
    for lake_id, lake_rows in result.groupby("GL_ID"):
        actual_dates = set(lake_rows["date"])
        if actual_dates != expected_date_values:
            raise ValueError(
                f"{lake_id} does not contain every month from "
                f"{START_YEAR}-01 through {END_YEAR}-12."
            )

    if result.duplicated(KEY_COLUMNS).any():
        raise ValueError("Filtered output contains duplicate master keys.")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_FILE, index=False)

    missing_s2 = {}
    for column in ["S2_NDWI_mean", "S2_water_area_km2"]:
        if column in result.columns:
            missing_s2[column] = int(result[column].isna().sum())

    print("=" * 70)
    print("2019-2025 MASTER DATASET PREPROCESSING")
    print("=" * 70)
    print(f"Input:                  {INPUT_FILE}")
    print(f"Output:                 {OUTPUT_FILE}")
    print(f"Filtered period:        {START_YEAR}-01 to {END_YEAR}-12")
    print(f"Unique lakes:           {lake_count:,}")
    print(f"Months per lake:        {MONTHS_PER_LAKE}")
    print(f"Expected output rows:   {expected_row_count:,}")
    print(f"Actual output rows:     {len(result):,}")
    print(f"Duplicate master keys:  {result.duplicated(KEY_COLUMNS).sum()}")
    for column, count in missing_s2.items():
        print(f"Missing {column}: {count:,}")
    print("\nAll coverage and key checks passed.")


if __name__ == "__main__":
    main()