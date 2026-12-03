
from pathlib import Path
import gc
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA = PROJECT_ROOT / "data" / "raw"

FAILURES_FOLDER = RAW_DATA / "MOT Testing data failure item (2024)"

print("\n========== MONTHLY MOT FAILURE-ITEM DUPLICATE AUDIT ==========")

monthly_failures = []

for month in range(1, 13):
    month_str = f"{month:02d}"

    failures_path = (
        FAILURES_FOLDER / f"test_item_2024{month_str}.csv"
    )

    print(f"\nAuditing month {month_str}...")

    failures = pd.read_csv(
        failures_path,
        sep=",",
        dtype="string"
    )

    # Remove repeated CSV header rows
    failures = failures[failures["test_id"] != "test_id"]

    total_rows = len(failures)
    unique_test_ids = failures["test_id"].nunique()

    # Count completely identical failure records
    exact_duplicate_rows = failures.duplicated().sum()

    # Count rows identical to the immediately preceding row
    consecutive_duplicate_rows = (
        failures.eq(failures.shift()).all(axis=1).sum()
    )

    # Count duplicate occurrences that are not immediately consecutive
    non_consecutive_duplicate_rows = (
        exact_duplicate_rows - consecutive_duplicate_rows
    )

    # Remove exact duplicates temporarily
    unique_failure_rows = failures.drop_duplicates()

    unique_defect_rows = len(unique_failure_rows)

    monthly_failures.append({
        "month": month_str,
        "total_rows": total_rows,
        "unique_test_ids": unique_test_ids,
        "unique_defect_rows": unique_defect_rows,
        "exact_duplicate_rows": exact_duplicate_rows,
        "consecutive_duplicate_rows": consecutive_duplicate_rows,
        "non_consecutive_duplicate_rows": non_consecutive_duplicate_rows
    })

    del failures
    del unique_failure_rows
    gc.collect()

summary = pd.DataFrame(monthly_failures)

print("\n========== FAILURE-ITEM MONTHLY SUMMARY ==========")
print(summary.to_string(index=False))
