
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

print("\n========== REPEATED HEADER INVESTIGATION ==========")

# Check for repeated headers in the results dataset
repeated_results_headers = (
    results["test_id"].eq("test_id")
    | results["make"].eq("make")
    | results["test_class_id"].eq("test_class_id")
)

# Check for repeated headers in the failure dataset
repeated_failure_headers = (
    failures["test_id"].eq("test_id")
    | failures["rfr_id"].eq("rfr_id")
    | failures["rfr_type_code"].eq("rfr_type_code")
)

print(
    "Repeated headers in results:",
    repeated_results_headers.sum()
)

print(
    "Repeated headers in failures:",
    repeated_failure_headers.sum()
)

print("\nExample repeated results headers:")
print(results[repeated_results_headers].head(5).to_string(index=False))

print("\nExample repeated failure headers:")
print(failures[repeated_failure_headers].head(5).to_string(index=False))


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
print("\n========== REMOVING REPEATED HEADERS ==========")

results_before = len(results)
failures_before = len(failures)

# Remove repeated header rows from results
results = results[
    results["test_id"] != "test_id"
].copy()

# Remove repeated header rows from failures
failures = failures[
    failures["test_id"] != "test_id"
].copy()

print("Results header rows removed:", results_before - len(results))
print("Failure header rows removed:", failures_before - len(failures))

print("Clean results rows:", len(results))
print("Clean failure rows:", len(failures))
print("\n========== TEST CLASS INVESTIGATION ==========")

for class_id in ["3", "4", "5", "7"]:
    print(f"\nTest class: {class_id}")

    class_rows = results[
        results["test_class_id"] == class_id
    ]

    print("Number of result records:", len(class_rows))
    print("Unique test IDs:", class_rows["test_id"].nunique())

    print(
        "Example vehicle makes:",
        class_rows["make"].value_counts().head(5).to_dict()
    )

print("\n========== MISSING RFR LOOKUP INVESTIGATION ==========")

missing_rfr_ids = [
    "30012", "30006", "30016", "30002",
    "30014", "30004", "30009"
]

for rfr_id in missing_rfr_ids:
    print(f"\nRFR ID: {rfr_id}")

    matching_rows = details[
        details["rfr_id"] == rfr_id
    ]

    if matching_rows.empty:
        print("No entries found in any vehicle class.")
    else:
        print(
            matching_rows[
                [
                    "rfr_id",
                    "test_class_id",
                    "test_item_id",
                    "rfr_deficiency_category",
                    "rfr_desc"
                ]
            ].to_string(index=False)
        )

print("\n========== CLASS 5 AND 7 LOOKUP CHECK ==========")

for class_id in ["5", "7"]:
    print(f"\nTest class {class_id}:")

    class_details = details[
        details["test_class_id"] == class_id
    ]

    print("Lookup records:", len(class_details))
    print("Unique RFR IDs:", class_details["rfr_id"].nunique())

    print("Available brake-related RFR IDs:")
    print(
        class_details[
            class_details["rfr_desc"].str.contains(
                "efficiency|across an axle",
                case=False,
                na=False
            )
        ][["rfr_id", "test_class_id", "rfr_desc"]]
        .drop_duplicates()
        .to_string(index=False)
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

print("\n========== UNMATCHED DEFECT INVESTIGATION ==========")

# Isolate records that did not match the defect lookup
unmatched = decoded[decoded["_merge"] == "left_only"].copy()

# Separate records associated with conflicting test classes
ambiguous_mask = unmatched["test_id"].isin(ambiguous_ids)

ambiguous_unmatched = unmatched[ambiguous_mask]
other_unmatched = unmatched[~ambiguous_mask]

# Separate records with and without a usable test class
missing_class = other_unmatched[
    other_unmatched["test_class_id"].isna()
]

valid_class_unmatched = other_unmatched[
    other_unmatched["test_class_id"].notna()
]

print("\n========== UNMATCHED VEHICLE INVESTIGATION ==========")

unmatched_vehicle_data = valid_class_unmatched.merge(
    results[
        [
            "test_id",
            "make",
            "model",
            "test_type",
            "test_result"
        ]
    ].drop_duplicates(subset=["test_id"]),
    on="test_id",
    how="left",
    validate="many_to_one"
)

print("\nVehicle makes:")
print(
    unmatched_vehicle_data["make"]
    .value_counts()
    .head(15)
    .to_string()
)

print("\nVehicle models:")
print(
    unmatched_vehicle_data["model"]
    .value_counts()
    .head(15)
    .to_string()
)
print("\nAvailable columns:")
print(unmatched_vehicle_data.columns.tolist())

print("\nRecords by test class:")
print(
    unmatched_vehicle_data["test_class_id"]
    .value_counts(dropna=False)
    .to_string()
)

print("\nDetailed unmatched records:")
print(
    unmatched_vehicle_data[
        [
            "rfr_id",
            "test_class_id",
            "make",
            "model",
            "test_type",
            "test_result"
        ]
    ].drop_duplicates()
    .head(25)
    .to_string(index=False)
)

print("Total unmatched records:", len(unmatched))
print("Unmatched records with conflicting test classes:", len(ambiguous_unmatched))
print("Other unmatched records:", len(other_unmatched))
print("Other records without a test class:", len(missing_class))
print("Records with a valid class but no defect lookup:", len(valid_class_unmatched))

print("\nUnmatched records grouped by RFR ID and test class:")

print(
    valid_class_unmatched
    .groupby(["rfr_id", "test_class_id", "rfr_type_code"], dropna=False)
    .size()
    .reset_index(name="record_count")
    .sort_values("record_count", ascending=False)
    .head(20)
    .to_string(index=False)
)

print("\nExample unmatched records with valid classes:")

print(
    valid_class_unmatched[
        ["test_id", "rfr_id", "test_class_id", "rfr_type_code"]
    ]
    .head(15)
    .to_string(index=False)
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

print("\n========== DUPLICATE FREQUENCY CHECK ==========")

duplicate_counts = results.value_counts(dropna=False).reset_index(name="count")

print("Number of rows appearing more than once:",
      (duplicate_counts["count"] > 1).sum())

print("\nMost frequently duplicated result rows:")
print(
    duplicate_counts
    .sort_values("count", ascending=False)
    .head(10)
    .to_string(index=False)
)
print("\n========== INVESTIGATING MOST DUPLICATED TEST ==========")

target_test_id = "1586552547"

target_rows = results[
    results["test_id"] == target_test_id
]

print("Total rows for test ID:", len(target_rows))
print("Unique complete records:", len(target_rows.drop_duplicates()))

print("\nResult records:")
print(target_rows.drop_duplicates().to_string(index=False))

target_failures = failures[
    failures["test_id"] == target_test_id
]

print("\nRelated failure records:", len(target_failures))
print("\nDistinct failure records:")
print(target_failures.drop_duplicates().to_string(index=False))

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
print("\n========== EXACT DUPLICATE RESULT CHECK ==========")

target_test_id = "1586552547"

target_rows = results[
    results["test_id"] == target_test_id
]

print("Total result rows:", len(target_rows))
print("Unique result rows:", len(target_rows.drop_duplicates()))
print("Duplicate result rows:", target_rows.duplicated().sum())

print("\nDistinct result records:")
print(target_rows.drop_duplicates().to_string(index=False))

print("\n========== MATCHING FAILURE DUPLICATE CHECK ==========")

target_failures = failures[
    failures["test_id"] == target_test_id
]

print("Total failure rows:", len(target_failures))
print("Unique failure rows:", len(target_failures.drop_duplicates()))
print("Duplicate failure rows:", target_failures.duplicated().sum())

print("\nDistinct failure records:")
print(target_failures.drop_duplicates().to_string(index=False))

print("\n========== FAILURE DUPLICATE FREQUENCIES ==========")

# Re-select the records directly from the cleaned failure dataset.
target_failures_check = failures[
    failures["test_id"] == target_test_id
].copy()

# Include rows containing missing values when counting identical records.
failure_frequencies = (
    target_failures_check
    .value_counts(dropna=False)
    .reset_index(name="frequency")
)

print(failure_frequencies.to_string(index=False))
print("Total failure rows:", len(target_failures_check))

print("\n========== RESULT DUPLICATE FREQUENCY ==========")

target_results_check = results[
    results["test_id"] == target_test_id
].copy()

result_frequencies = (
    target_results_check
    .value_counts(dropna=False)
    .reset_index(name="frequency")
)

print(result_frequencies.to_string(index=False))
print("Total result rows:", len(target_results_check))
print("\n========== ORIGINAL CSV ROW POSITION CHECK ==========")

# Check the original row positions retained by pandas
target_result_positions = results[
    results["test_id"] == target_test_id
].index.tolist()

target_failure_positions = failures[
    failures["test_id"] == target_test_id
].index.tolist()

print("\nMOT result row positions:")
print(target_result_positions[:30])

print("\nMOT result position differences:")
print(pd.Series(target_result_positions).diff().dropna().head(30).tolist())

print("\nFailure item row positions:")
print(target_failure_positions[:50])

print("\nFailure position differences:")
print(pd.Series(target_failure_positions).diff().dropna().head(50).tolist())

print("\n========== DUPLICATE BLOCK BOUNDARY CHECK ==========")

print("\nMOT results around duplicated block:")

start = target_result_positions[0]
end = target_result_positions[-1]

print("\nRows immediately before:")
print(results.loc[start - 3:start - 1, ["test_id", "make", "model", "test_date"]])

print("\nFirst duplicated rows:")
print(results.loc[start:start + 2, ["test_id", "make", "model", "test_date"]])

print("\nLast duplicated rows:")
print(results.loc[end - 2:end, ["test_id", "make", "model", "test_date"]])

print("\nRows immediately after:")
print(results.loc[end + 1:end + 3, ["test_id", "make", "model", "test_date"]])

print("\n========== SECOND DUPLICATE TEST CHECK ==========")

second_test_id = "1502694417"

second_positions = results[
    results["test_id"] == second_test_id
].index.tolist()

print("Number of occurrences:", len(second_positions))
print("Number of unique records:", results[
    results["test_id"] == second_test_id
].drop_duplicates().shape[0])

print("\nFirst rows:")
print(results.loc[second_positions[0]:second_positions[0] + 2,
                  ["test_id", "make", "model", "test_date"]])

print("\nLast rows:")
print(results.loc[second_positions[-1] - 2:second_positions[-1],
                  ["test_id", "make", "model", "test_date"]])

print("\nRows immediately before:")
print(results.loc[second_positions[0] - 2:second_positions[0] - 1,
                  ["test_id", "make", "model", "test_date"]])

print("\nRows immediately after:")
print(results.loc[second_positions[-1] + 1:second_positions[-1] + 2,
                  ["test_id", "make", "model", "test_date"]])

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

print("\n========== CORE DATA CONFLICT ANALYSIS ==========")

unique_results = results.drop_duplicates()

core_columns = [
    "test_date",
    "test_class_id",
    "test_type",
    "test_result",
    "test_mileage",
    "completed_date"
]
conflict_counts = (
    unique_results
    .groupby("test_id")[core_columns]
    .nunique(dropna=False)
)

core_conflicts = conflict_counts[
    (conflict_counts > 1).any(axis=1)
]

print("Unique test IDs:", conflict_counts.shape[0])
print("Test IDs with core data conflicts:", len(core_conflicts))

print("\nConflicts by core column:")
print((conflict_counts > 1).sum().sort_values(ascending=False))

print("\nExamples of core conflicts:")
example_ids = core_conflicts.head(5).index

print(
    unique_results[
        unique_results["test_id"].isin(example_ids)
    ][["test_id"] + core_columns].to_string(index=False)
)
print("\n========== FULL TEST CLASS DISTRIBUTION ==========")

class_distribution = (
    unique_results
    .groupby("test_class_id")
    .agg(
        total_records=("test_id", "size"),
        unique_test_ids=("test_id", "nunique")
    )
    .sort_index()
)

print("\n========== CLASS 4 DATA QUALITY CHECK ==========")

class_4 = unique_results[
    unique_results["test_class_id"] == "4"
].copy()

class_4_conflicts = (
    class_4.groupby("test_id")[core_columns]
    .nunique(dropna=False)
)

class_4_conflicts = class_4_conflicts[
    (class_4_conflicts > 1).any(axis=1)
]

print("Class 4 records:", len(class_4))
print("Unique Class 4 test IDs:", class_4["test_id"].nunique())
print("Class 4 test IDs with core conflicts:", len(class_4_conflicts))

print("\nConflicts by column:")
print(
    (class_4.groupby("test_id")[core_columns]
     .nunique(dropna=False) > 1)
    .sum()
    .sort_values(ascending=False)
)
print("\n========== CLASS 4 MILEAGE CONFLICT INVESTIGATION ==========")

mileage_conflict_ids = class_4_conflicts[
    class_4_conflicts["test_mileage"] > 1
].index

mileage_conflict_examples = class_4[
    class_4["test_id"].isin(mileage_conflict_ids)
]

print("Mileage-conflicting test IDs:", len(mileage_conflict_ids))

print("\nFirst 20 examples:")
print(
    mileage_conflict_examples[
        ["test_id", "make", "model", "test_date", "test_mileage"]
    ]
    .sort_values("test_id")
    .head(20)
    .to_string(index=False)
)
print("\n========== CLASS 4 MILEAGE QUALITY BREAKDOWN ==========")

mileage_stats = (
    class_4.groupby("test_id")["test_mileage"]
    .agg(
        unique_values=lambda x: x.nunique(),
        has_missing=lambda x: x.isna().any(),
        all_missing=lambda x: x.isna().all()
    )
)

multiple_readings = mileage_stats[
    mileage_stats["unique_values"] > 1
]

mixed_missing = mileage_stats[
    mileage_stats["has_missing"]
    & ~mileage_stats["all_missing"]
]

all_missing = mileage_stats[
    mileage_stats["all_missing"]
]

print("Test IDs with multiple distinct mileage readings:", len(multiple_readings))
print("Test IDs with both missing and recorded mileage:", len(mixed_missing))
print("Test IDs with entirely missing mileage:", len(all_missing))
print("Total unique Class 4 test IDs:", len(mileage_stats))

print(class_distribution.to_string())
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


print("\n========== CLASS 4 FAILURE LABEL DISTRIBUTION ==========")

# Keep only failure records confidently linked to Class 4
class_4_failures = decoded[
    (decoded["test_class_id"] == "4")
    & (decoded["_merge"] == "both")
].copy()

print("Total Class 4 failure records:", len(class_4_failures))
print(
    "Unique Class 4 test IDs:",
    class_4_failures["test_id"].nunique()
)

# Count the original records by failure-record type
print("\nFailure-record types (including duplicates):")
print(
    class_4_failures["rfr_type_code"]
    .value_counts(dropna=False)
)

# Remove exact duplicate failure entries for comparison
deduplication_columns = [
    "test_id",
    "rfr_id",
    "rfr_type_code",
    "mot_test_rfr_location_type_id",
    "completed_date"
]

class_4_failures_unique = class_4_failures.drop_duplicates(
    subset=deduplication_columns
)

print("\nFailure-record types (after exact duplicate removal):")
print(
    class_4_failures_unique["rfr_type_code"]
    .value_counts(dropna=False)
)

print(
    "\nUnique failure entries:",
    len(class_4_failures_unique)
)
print(
    "Duplicate failure entries removed for comparison:",
    len(class_4_failures) - len(class_4_failures_unique)
)


print("\n========== CLASS 4 MOST COMMON DEFECTS ==========")

# Add vehicle-group descriptions to the existing decoded defect records
class_4_failures_decoded = class_4_failures_unique.merge(
    groups[
        ["test_item_id", "test_class_id", "item_name"]
    ],
    on=["test_item_id", "test_class_id"],
    how="left",
    validate="many_to_one"
)

# Count the most common defects
common_defects = (
    class_4_failures_decoded
    .groupby(
        ["rfr_id", "rfr_desc", "rfr_deficiency_category", "item_name"],
        dropna=False
    )
    .size()
    .reset_index(name="record_count")
    .sort_values("record_count", ascending=False)
)

print("\nTop 30 most common defects:")
print(common_defects.head(30).to_string(index=False))

print(
    "\nNumber of distinct defect descriptions:",
    class_4_failures_decoded["rfr_desc"].nunique()
)

print("\nDefect records by deficiency category:")
print(
    class_4_failures_decoded["rfr_deficiency_category"]
    .value_counts(dropna=False)
)