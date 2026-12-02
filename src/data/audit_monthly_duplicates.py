
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA = PROJECT_ROOT / "data" / "raw"

RESULTS_FOLDER = RAW_DATA / "MOT testing data results (2024)"

print("\n========== MONTHLY MOT RESULTS DUPLICATE AUDIT ==========")

monthly_results = []

for month in range(1, 13):
    month_str = f"{month:02d}"

    results_path = RESULTS_FOLDER / f"test_result_2024{month_str}.csv"

    print(f"\nAuditing month {month_str}...")

    results = pd.read_csv(
        results_path,
        sep=",",
        escapechar="\\",
        dtype={"test_id": "string"}
    )

    # Remove repeated CSV header rows
    results = results[results["test_id"] != "test_id"]

    total_rows = len(results)
    unique_test_ids = results["test_id"].nunique()

    # Count completely identical rows
    exact_duplicate_rows = results.duplicated().sum()

    # Remove exact duplicates temporarily to identify conflicting test IDs
    unique_rows = results.drop_duplicates()

    conflicting_test_ids = (
        unique_rows[
            unique_rows.duplicated(
                subset=["test_id"],
                keep=False
            )
        ]["test_id"]
        .nunique()
    )

    monthly_results.append({
        "month": month_str,
        "total_rows": total_rows,
        "unique_test_ids": unique_test_ids,
        "exact_duplicate_rows": exact_duplicate_rows,
        "conflicting_test_ids": conflicting_test_ids
    })

summary = pd.DataFrame(monthly_results)

print("\n========== RESULTS MONTHLY SUMMARY ==========")
print(summary.to_string(index=False))
