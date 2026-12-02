
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA = PROJECT_ROOT / "data" / "raw"

RESULTS_FOLDER = RAW_DATA / "MOT testing data results (2024)"
FAILURES_FOLDER = RAW_DATA / "MOT Testing data failure item (2024)"

print("\n========== MONTHLY MOT DUPLICATE AUDIT ==========")

monthly_results = []
monthly_failures = []

for month in range(1, 13):
    month_str = f"{month:02d}"

    results_path = RESULTS_FOLDER / f"test_result_2024{month_str}.csv"
    failures_path = FAILURES_FOLDER / f"test_item_2024{month_str}.csv"

    print(f"\nAuditing month {month_str}...")

    # Read only the columns needed for duplicate checks
    results = pd.read_csv(
        results_path,
        sep=",",
        escapechar="\\",
        usecols=["test_id"],
        dtype={"test_id": "string"}
    )

    failures = pd.read_csv(
        failures_path,
        sep=",",
        usecols=["test_id"],
        dtype={"test_id": "string"}
    )

    # Remove repeated CSV header rows
    results = results[results["test_id"] != "test_id"]
    failures = failures[failures["test_id"] != "test_id"]

    result_total = len(results)
    result_unique = results["test_id"].nunique()
    result_duplicate_rows = result_total - result_unique

    failure_total = len(failures)
    failure_unique_tests = failures["test_id"].nunique()
    failure_rows_beyond_unique_test_ids = failure_total - failure_unique_tests
    monthly_results.append({
        "month": month_str,
        "total_rows": result_total,
        "unique_test_ids": result_unique,
        "rows_beyond_unique_test_ids": result_duplicate_rows
    })

    monthly_failures.append({
        "month": month_str,
        "total_rows": failure_total,
        "unique_test_ids": failure_unique_tests,
        "rows_beyond_unique_test_ids": failure_total - failure_unique_tests
    })

results_summary = pd.DataFrame(monthly_results)
failures_summary = pd.DataFrame(monthly_failures)

print("\n========== RESULTS MONTHLY SUMMARY ==========")
print(results_summary.to_string(index=False))

print("\n========== FAILURE MONTHLY SUMMARY ==========")
print(failures_summary.to_string(index=False))
