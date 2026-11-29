
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA = PROJECT_ROOT / "data" / "raw"

RESULTS_FOLDER = RAW_DATA / "MOT testing data results (2024)"
FAILURES_FOLDER = RAW_DATA / "MOT Testing data failure item (2024)"
LOOKUP_FOLDER = RAW_DATA / "MOT lookup tables"

# Load January 2024 files initially
results_path = RESULTS_FOLDER / "test_result_202401.csv"
failures_path = FAILURES_FOLDER / "test_item_202401.csv"

# Load lookup tables
details_path = LOOKUP_FOLDER / "item_detail.csv"
groups_path = LOOKUP_FOLDER / "item_group.csv"

print("Loading January 2024 data...")

results = pd.read_csv(
    results_path,
    sep=",",
    escapechar="\\"
)
failures = pd.read_csv(failures_path, sep=",")

details = pd.read_csv(details_path, sep="|")
groups = pd.read_csv(groups_path, sep="|")

print("\nRESULTS COLUMNS:")
print([repr(col) for col in results.columns])

print("\nFAILURE COLUMNS:")
print([repr(col) for col in failures.columns])

print("\nLOOKUP COLUMNS:")
print([repr(col) for col in details.columns])

print("\n========== DATASET SIZES ==========")
print("MOT results:", len(results))
print("Failure items:", len(failures))
print("Defect lookup records:", len(details))
print("Group lookup records:", len(groups))

# Check whether each failure record has a matching MOT result
print("\n========== TEST ID COVERAGE ==========")

result_ids = results["test_id"].drop_duplicates()
failure_ids = failures["test_id"].drop_duplicates()

matched_tests = failure_ids.isin(result_ids).sum()

print("Unique failure test IDs:", len(failure_ids))
print("Matched test IDs:", matched_tests)
print("Unmatched test IDs:", len(failure_ids) - matched_tests)

# Attach vehicle test class to each failure item
failures_with_class = failures.merge(
    results[["test_id", "test_class_id"]].drop_duplicates(),
    on="test_id",
    how="left"
)

print("\n========== DEFECT LOOKUP COVERAGE ==========")

decoded = failures_with_class.merge(
    details,
    on=["rfr_id", "test_class_id"],
    how="left",
    indicator=True
)

matched_defects = (decoded["_merge"] == "both").sum()
unmatched_defects = (decoded["_merge"] == "left_only").sum()

print("Total failure records:", len(decoded))
print("Matched defect records:", matched_defects)
print("Unmatched defect records:", unmatched_defects)
print(
    "Lookup coverage:",
    round(matched_defects / len(decoded) * 100, 2),
    "%"
)

# Check broader vehicle-system group coverage
print("\n========== VEHICLE GROUP COVERAGE ==========")

grouped = decoded.merge(
    groups,
    on=["test_item_id", "test_class_id"],
    how="left",
    indicator="group_merge"
)

matched_groups = (grouped["group_merge"] == "both").sum()

print("Records with a matched group:", matched_groups)
print("Records without a matched group:", len(grouped) - matched_groups)

# Inspect some decoded defects
print("\n========== DECODED DEFECT EXAMPLES ==========")

columns_to_show = [
    "rfr_id",
    "rfr_type_code",
    "rfr_desc",
    "rfr_deficiency_category",
    "item_name"
]

print(
    grouped[columns_to_show]
    .drop_duplicates()
    .head(15)
    .to_string(index=False)
)

# Check repeated MOT result records
print("\n========== MOT RESULT DUPLICATES ==========")

print("Total result rows:", len(results))
print("Unique test IDs:", results["test_id"].nunique())
print("Duplicate rows:", results.duplicated().sum())


print("\n========== DUPLICATE TEST ID INVESTIGATION ==========")

# Find test IDs that appear more than once
duplicate_ids = results[
    results.duplicated(subset=["test_id"], keep=False)
]

print("Rows belonging to repeated test IDs:", len(duplicate_ids))
print("Unique repeated test IDs:", duplicate_ids["test_id"].nunique())

# Check whether the repeated rows are completely identical
print(
    "Completely duplicated rows:",
    results.duplicated().sum()
)

# Show one example of a repeated test ID
if not duplicate_ids.empty:
    example_id = duplicate_ids["test_id"].iloc[0]

    print("\nExample repeated test ID:", example_id)

    print(
        results[results["test_id"] == example_id]
        .to_string(index=False)
    )
    print("\n========== CONFLICTING TEST ID CHECK ==========")

# Remove completely identical rows
unique_rows = results.drop_duplicates()

# Count unique test IDs after removing exact duplicates
print("Rows after removing exact duplicates:", len(unique_rows))
print("Unique test IDs:", unique_rows["test_id"].nunique())

# Find test IDs that still have multiple different records
conflicting_ids = unique_rows[
    unique_rows.duplicated(subset=["test_id"], keep=False)
]

print("Rows with conflicting test IDs:", len(conflicting_ids))
print("Number of conflicting test IDs:", conflicting_ids["test_id"].nunique())

# Display an example if any exist
if not conflicting_ids.empty:
    example_id = conflicting_ids["test_id"].iloc[0]

    print("\nExample of conflicting records:")
    print(
        conflicting_ids[conflicting_ids["test_id"] == example_id]
        .to_string(index=False)
    )
    print("\n========== CONFLICTING COLUMN ANALYSIS ==========")

# Use the data after removing exact duplicate rows
conflict_columns = [
    "vehicle_id",
    "test_date",
    "test_class_id",
    "test_type",
    "test_result",
    "test_mileage",
    "postcode_area",
    "make",
    "model",
    "colour",
    "fuel_type",
    "cylinder_capacity",
    "first_use_date",
    "completed_date"
]

# Count how many distinct values each test ID has in each column
variation = unique_rows.groupby("test_id")[conflict_columns].nunique(
    dropna=False
)

# Count test IDs with more than one value in each column
for column in conflict_columns:
    count = (variation[column] > 1).sum()

    print(f"{column}: {count:,} conflicting test IDs")
    