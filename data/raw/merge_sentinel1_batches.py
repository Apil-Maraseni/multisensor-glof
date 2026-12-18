"""Combine all Sentinel-1 batch CSVs into one raw CSV.

Run from any directory:
    python data/raw/merge_sentinel1_batches.py
"""

from pathlib import Path

import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
INPUT_DIR = SCRIPT_DIR / "Sentinal 1 Updated"
OUTPUT_FILE = INPUT_DIR / "s1_all_batches_merged.csv"


def main():
    batch_files = sorted(
        path
        for path in INPUT_DIR.glob("*.csv")
        if path.name.lower().startswith("s1_batch_")
    )

    if not batch_files:
        raise FileNotFoundError(
            f"No Sentinel-1 batch CSVs found in {INPUT_DIR}"
        )

    print(f"Found {len(batch_files)} batch files:")
    for path in batch_files:
        print(f"  - {path.name}")

    frames = []
    expected_columns = None

    for path in batch_files:
        frame = pd.read_csv(path, dtype={"GL_ID": "string"})

        if expected_columns is None:
            expected_columns = list(frame.columns)
        elif list(frame.columns) != expected_columns:
            raise ValueError(
                f"Column names or order do not match in {path.name}."
            )

        missing_keys = {"GL_ID", "date"} - set(frame.columns)
        if missing_keys:
            raise ValueError(
                f"{path.name} is missing required columns: "
                f"{sorted(missing_keys)}"
            )

        frame["_merge_source"] = path.name
        frames.append(frame)
        print(f"Read {len(frame):,} rows from {path.name}")

    merged = pd.concat(frames, ignore_index=True)
    duplicates = merged.duplicated(
        subset=["GL_ID", "date"],
        keep=False,
    )

    if duplicates.any():
        duplicate_rows = merged.loc[duplicates]
        duplicate_keys = duplicate_rows[["GL_ID", "date"]].drop_duplicates()
        print(
            f"\nWARNING: {len(duplicate_keys):,} duplicate "
            f"(GL_ID, date) keys found across batches."
        )
        print("Sample overlapping keys and their source files:")
        sample_keys = duplicate_keys.head(10)
        sample_rows = duplicate_rows.merge(
            sample_keys,
            on=["GL_ID", "date"],
            how="inner",
        )
        print(
            sample_rows[
                ["GL_ID", "date", "_merge_source"]
            ].sort_values(["GL_ID", "date", "_merge_source"])
            .to_string(index=False)
        )
        print("All rows are retained; resolve overlaps before analysis if needed.")
    else:
        print("\nNo duplicate (GL_ID, date) keys found.")

    merged = merged.drop(columns="_merge_source")
    merged.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSaved {len(merged):,} rows to:\n{OUTPUT_FILE}")


if __name__ == "__main__":
    main()
