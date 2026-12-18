"""
Compare the new and previous GLOF master multisensor datasets.

Run from any directory:
    python src/preprocessing/compare-master-datasets.py

Outputs:
    data/processed/master_column_comparison.csv
    data/processed/master_comparison_report.txt
"""

from pathlib import Path
import pandas as pd
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

NEW_FILE = PROCESSED_DIR / "master_merged.csv"
OLD_FILE = PROCESSED_DIR / "master_multisensor_merged.csv"
COLUMN_REPORT = PROCESSED_DIR / "master_column_comparison.csv"
TEXT_REPORT = PROCESSED_DIR / "master_comparison_report.txt"

KEY_COLUMNS = ["GL_ID", "date", "year", "month"]


def format_number(value):
    if pd.isna(value):
        return "n/a"
    return f"{value:.8g}"


if not NEW_FILE.exists():
    raise FileNotFoundError(f"New master file not found: {NEW_FILE}")
if not OLD_FILE.exists():
    raise FileNotFoundError(f"Old master file not found: {OLD_FILE}")

new_df = pd.read_csv(NEW_FILE, dtype={"GL_ID": "string"})
old_df = pd.read_csv(OLD_FILE, dtype={"GL_ID": "string"})

for name, df in [("new", new_df), ("old", old_df)]:
    missing_keys = [column for column in KEY_COLUMNS if column not in df.columns]
    if missing_keys:
        raise ValueError(f"{name} master is missing key columns: {missing_keys}")

    duplicate_keys = df.duplicated(subset=KEY_COLUMNS, keep=False).sum()
    if duplicate_keys:
        raise ValueError(
            f"{name} master contains {duplicate_keys:,} rows with duplicate master keys"
        )

new_df = new_df.set_index(KEY_COLUMNS)
old_df = old_df.set_index(KEY_COLUMNS)

common_keys = new_df.index.intersection(old_df.index)
new_only_keys = new_df.index.difference(old_df.index)
old_only_keys = old_df.index.difference(new_df.index)

common_new = new_df.loc[common_keys]
common_old = old_df.loc[common_keys]

comparison_rows = []
all_columns = sorted(set(new_df.columns).union(old_df.columns))

for column in all_columns:
    row = {
        "column": column,
        "in_new": column in new_df.columns,
        "in_old": column in old_df.columns,
        "new_null_count": int(new_df[column].isna().sum()) if column in new_df else None,
        "old_null_count": int(old_df[column].isna().sum()) if column in old_df else None,
        "compared_values": None,
        "exact_matches": None,
        "exact_match_percent": None,
        "null_match_percent": None,
        "mae": None,
        "rmse": None,
        "correlation": None,
        "mean_absolute_difference_percent": None,
    }

    if column not in new_df.columns or column not in old_df.columns:
        comparison_rows.append(row)
        continue

    new_values = common_new[column]
    old_values = common_old[column]

    both_null = new_values.isna() & old_values.isna()
    both_not_null = new_values.notna() & old_values.notna()
    null_matches = int(both_null.sum())
    compared_values = int(both_not_null.sum())

    exact_matches = 0
    mae = np.nan
    rmse = np.nan
    correlation = np.nan
    relative_difference = np.nan

    if compared_values:
        new_numeric = pd.to_numeric(new_values[both_not_null], errors="coerce")
        old_numeric = pd.to_numeric(old_values[both_not_null], errors="coerce")
        numeric_mask = new_numeric.notna() & old_numeric.notna()

        if numeric_mask.sum():
            new_numeric = new_numeric[numeric_mask]
            old_numeric = old_numeric[numeric_mask]
            exact_matches = int(
                np.isclose(new_numeric, old_numeric, rtol=1e-9, atol=1e-9).sum()
            )
            differences = new_numeric - old_numeric
            mae = float(np.mean(np.abs(differences)))
            rmse = float(np.sqrt(np.mean(differences ** 2)))

            if new_numeric.nunique() > 1 and old_numeric.nunique() > 1:
                correlation = float(new_numeric.corr(old_numeric))

            denominators = np.abs(old_numeric)
            nonzero = denominators > 0
            if nonzero.any():
                relative_difference = float(
                    np.mean(
                        np.abs(differences[nonzero]) / denominators[nonzero]
                    ) * 100
                )
        else:
            exact_matches = int(
                (new_values[both_not_null].astype(str)
                 == old_values[both_not_null].astype(str)).sum()
            )

    total_aligned = len(common_keys)
    row.update({
        "compared_values": compared_values,
        "exact_matches": exact_matches,
        "exact_match_percent": (
            exact_matches / compared_values * 100 if compared_values else 100.0
            if compared_values == 0 and null_matches == total_aligned
            else None
        ),
        "null_match_percent": (
            (null_matches + compared_values) / total_aligned * 100
            if total_aligned else 100.0
        ),
        "mae": mae,
        "rmse": rmse,
        "correlation": correlation,
        "mean_absolute_difference_percent": relative_difference,
    })
    comparison_rows.append(row)

column_report = pd.DataFrame(comparison_rows)
column_report = column_report.sort_values(
    ["in_new", "in_old", "column"],
    ascending=[False, False, True],
)
column_report.to_csv(COLUMN_REPORT, index=False)

shared_columns = sorted(set(new_df.columns).intersection(old_df.columns))
overall_compared_values = 0
overall_exact_matches = 0
overall_null_matches = 0
overall_aligned_positions = 0

for column in shared_columns:
    new_values = common_new[column]
    old_values = common_old[column]
    both_not_null = new_values.notna() & old_values.notna()
    both_null = new_values.isna() & old_values.isna()

    compared_values = int(both_not_null.sum())
    null_matches = int(both_null.sum())
    exact_matches = 0

    if compared_values:
        new_numeric = pd.to_numeric(new_values[both_not_null], errors="coerce")
        old_numeric = pd.to_numeric(old_values[both_not_null], errors="coerce")
        numeric_mask = new_numeric.notna() & old_numeric.notna()

        if numeric_mask.sum():
            exact_matches = int(
                np.isclose(
                    new_numeric[numeric_mask],
                    old_numeric[numeric_mask],
                    rtol=1e-9,
                    atol=1e-9,
                ).sum()
            )
        else:
            exact_matches = int(
                (
                    new_values[both_not_null].astype(str)
                    == old_values[both_not_null].astype(str)
                ).sum()
            )

    overall_compared_values += compared_values
    overall_exact_matches += exact_matches
    overall_null_matches += null_matches
    overall_aligned_positions += len(common_keys)

overall_aligned_values = overall_compared_values + overall_null_matches
overall_similarity = (
    (overall_exact_matches + overall_null_matches)
    / overall_aligned_positions
    * 100
    if overall_aligned_positions and shared_columns
    else 100.0
)

report_lines = [
    "GLOF MASTER DATASET COMPARISON",
    "=" * 70,
    f"New file: {NEW_FILE}",
    f"Old file: {OLD_FILE}",
    "",
    "SHAPE",
    "-" * 70,
    f"New rows: {len(new_df):,}",
    f"Old rows: {len(old_df):,}",
    f"New columns: {len(new_df.columns)}",
    f"Old columns: {len(old_df.columns)}",
    f"Aligned keys: {len(common_keys):,}",
    f"Keys only in new file: {len(new_only_keys):,}",
    f"Keys only in old file: {len(old_only_keys):,}",
    "",
    "SCHEMA",
    "-" * 70,
    f"Only in new: {sorted(set(new_df.columns) - set(old_df.columns))}",
    f"Only in old: {sorted(set(old_df.columns) - set(new_df.columns))}",
    "",
    "OVERALL",
    "-" * 70,
    f"Shared columns: {len(shared_columns)}",
    f"Aligned value positions: {overall_aligned_positions:,}",
    f"Compared non-null values: {overall_compared_values:,}",
    f"Exact matching non-null values: {overall_exact_matches:,}",
    f"Matching null values: {overall_null_matches:,}",
    f"Overall exact-or-null match: {overall_similarity:.2f}% "
    f"(non-null values compared with a 1e-9 tolerance)",
    "",
    "COLUMN COMPARISON",
    "-" * 70,
]

for row in comparison_rows:
    if not row["in_new"] or not row["in_old"]:
        report_lines.append(
            f"{row['column']}: schema-only difference "
            f"(new={row['in_new']}, old={row['in_old']})"
        )
        continue

    exact = format_number(row["exact_match_percent"])
    mae = format_number(row["mae"])
    rmse = format_number(row["rmse"])
    correlation = format_number(row["correlation"])
    relative = format_number(row["mean_absolute_difference_percent"])

    report_lines.append(
        f"{row['column']}: "
        f"compared={row['compared_values']:,}, "
        f"exact={row['exact_matches']:,} ({exact}%), "
        f"MAE={mae}, RMSE={rmse}, "
        f"correlation={correlation}, "
        f"mean_relative_diff={relative}%, "
        f"null_match={format_number(row['null_match_percent'])}%"
    )

TEXT_REPORT.write_text(
    "\n".join(report_lines) + "\n",
    encoding="utf-8",
)

print("=" * 70)
print("GLOF MASTER DATASET COMPARISON")
print("=" * 70)
print(f"\nNew: {NEW_FILE}")
print(f"Old: {OLD_FILE}")
print(f"\nAligned rows: {len(common_keys):,}")
print(f"Keys only in new: {len(new_only_keys):,}")
print(f"Keys only in old: {len(old_only_keys):,}")
print(f"Overall exact-or-null match: {overall_similarity:.2f}%")
print(f"\nColumn report: {COLUMN_REPORT}")
print(f"Text report:   {TEXT_REPORT}")
