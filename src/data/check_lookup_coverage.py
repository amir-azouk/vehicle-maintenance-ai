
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
    escapechar="\\",
    dtype={
        "test_id": "string",
        "test_class_id": "string"
    }
)

failures = pd.read_csv(
    failures_path,
    sep=",",
    dtype={
        "test_id": "string",
        "rfr_id": "string"
    }
)

details = pd.read_csv(
    details_path,
    sep="|",
    dtype={
        "rfr_id": "string",
        "test_class_id": "string",
        "test_item_id": "string"
    }
)

groups = pd.read_csv(
    groups_path,
    sep="|",
    dtype={
        "test_item_id": "string",
        "test_class_id": "string"
    }
)
print("\n========== LOOKUP KEY DUPLICATE CHECK ==========")

detail_duplicates = details.duplicated(
    subset=["rfr_id", "test_class_id"]
).sum()

print("Duplicate defect lookup keys:", detail_duplicates)

group_duplicates = groups.duplicated(
    subset=["test_item_id", "test_class_id"]
).sum()

print("Duplicate vehicle group keys:", group_duplicates)

print("Original failure records:", len(failures))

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

# Attach vehicle test class only where the test ID has one unambiguous class
print("\n========== TEST CLASS MAPPING ==========")

class_counts = results.groupby("test_id")["test_class_id"].nunique(
    dropna=False
)

unambiguous_ids = class_counts[class_counts == 1].index
ambiguous_ids = class_counts[class_counts > 1].index

class_lookup = (
    results[
        results["test_id"].isin(unambiguous_ids)
        & results["test_class_id"].notna()
    ][["test_id", "test_class_id"]]
    .drop_duplicates(subset=["test_id"])
)

failures_with_class = failures.merge(
    class_lookup,
    on="test_id",
    how="left",
    validate="many_to_one"
)

ambiguous_failure_count = failures["test_id"].isin(ambiguous_ids).sum()

print("Test IDs with conflicting classes:", len(ambiguous_ids))
print("Failure records linked to conflicting classes:", ambiguous_failure_count)
print("Failure records before class mapping:", len(failures))
print("Failure records after class mapping:", len(failures_with_class))
print(
    "Failure records without a class:",
    failures_with_class["test_class_id"].isna().sum()
)


print("\n========== DEFECT LOOKUP COVERAGE ==========")

decoded = failures_with_class.merge(
    details,
    on=["rfr_id", "test_class_id"],
    how="left",
    indicator=True,
    validate="many_to_one"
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
    indicator="group_merge",
    validate="many_to_one"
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
print("\n========== TEST CLASS CONFLICT INVESTIGATION ==========")

# Find test IDs with multiple test classes
class_conflicts = unique_rows[
    unique_rows.duplicated(subset=["test_id"], keep=False)
]

# Identify IDs with more than one test class
conflicting_class_ids = variation[
    variation["test_class_id"] > 1
].index

class_conflicts = class_conflicts[
    class_conflicts["test_id"].isin(conflicting_class_ids)
]

print("Conflicting test class records:")

print(
    class_conflicts[
        ["test_id", "test_class_id", "test_result", "test_mileage"]
    ]
    .head(20)
    .to_string(index=False)
)
print("\n========== FAILURE RECORDS FOR CLASS CONFLICTS ==========")

# Get the test IDs with conflicting classes
conflicting_test_ids = conflicting_class_ids

# Find corresponding failure records
related_failures = failures[
    failures["test_id"].isin(conflicting_test_ids)
].copy()

print("Conflicting test IDs:", len(conflicting_test_ids))
print("Related failure records:", len(related_failures))

# Show failure records for the first five conflicting test IDs
example_ids = list(conflicting_test_ids[:5])

print("\nExample failure records:")

print(
    related_failures[
        related_failures["test_id"].isin(example_ids)
    ][
        ["test_id", "rfr_id", "rfr_type_code"]
    ]
    .to_string(index=False)
)
print("\n========== FAILURE ITEM DUPLICATE INVESTIGATION ==========")

# Remove completely identical failure records for analysis only
unique_failures = failures.drop_duplicates()

print("Total failure records:", len(failures))
print("Unique failure records:", len(unique_failures))
print("Exact duplicate failure records:", failures.duplicated().sum())

# Investigate duplicates among records linked to conflicting test IDs
conflict_failures = failures[
    failures["test_id"].isin(conflicting_test_ids)
].copy()

unique_conflict_failures = conflict_failures.drop_duplicates()

print("\nFailure records linked to conflicting test IDs:")
print("Original records:", len(conflict_failures))
print("Unique records:", len(unique_conflict_failures))
print("Exact duplicates:", conflict_failures.duplicated().sum())

# Show repeated defect records for one example test ID
if not unique_conflict_failures.empty:
    example_id = unique_conflict_failures["test_id"].iloc[0]

    print("\nExample test ID:", example_id)

    print(
        conflict_failures[
            conflict_failures["test_id"] == example_id
        ][["test_id", "rfr_id", "rfr_type_code"]]
        .to_string(index=False)
    )
