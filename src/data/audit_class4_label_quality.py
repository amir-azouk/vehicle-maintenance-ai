
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_PATH = (
    PROJECT_ROOT
    / "data/raw/MOT testing data results (2024)/test_result_202401.csv"
)

FAILURES_PATH = (
    PROJECT_ROOT
    / "data/raw/MOT Testing data failure item (2024)/test_item_202401.csv"
)

LOOKUP_PATH = (
    PROJECT_ROOT
    / "data/raw/MOT lookup tables/item_detail.csv"
)


def main():
    print("Loading January 2024 data...")

    results = pd.read_csv(
        RESULTS_PATH,
        sep=",",
        escapechar="\\",
        dtype="string",
    )

    failures = pd.read_csv(
        FAILURES_PATH,
        sep=",",
        dtype="string",
    )

    lookup = pd.read_csv(
        LOOKUP_PATH,
        sep="|",
        dtype="string",
    )

    # Remove repeated header rows found in the bulk files.
    results = results[
        results["test_id"] != "test_id"
    ].copy()

    failures = failures[
        failures["test_id"] != "test_id"
    ].copy()

    print(f"Results rows: {len(results):,}")
    print(f"Failure-item rows: {len(failures):,}")

    target_vehicle_id = "636592604"

    vehicle_history = results[
        results["vehicle_id"] == target_vehicle_id
    ].copy()

    print("\nAll January 2024 tests for this vehicle:")
    print(
        vehicle_history[
            [
                "test_id",
                "test_date",
                "test_type",
                "test_result",
                "test_mileage",
                "completed_date",
            ]
        ].sort_values("test_date").to_string(index=False)
    )

    print("\nSearching all 2024 results files for this vehicle...")

    results_folder = (
        PROJECT_ROOT / "data/raw/MOT testing data results (2024)"
    )

    history_records = []

    columns_to_read = [
        "test_id",
        "vehicle_id",
        "test_date",
        "test_type",
        "test_result",
        "test_mileage",
        "completed_date",
    ]

    for file_path in sorted(results_folder.glob("test_result_*.csv")):
        for chunk in pd.read_csv(
            file_path,
            sep=",",
            escapechar="\\",
            dtype="string",
            usecols=columns_to_read,
            chunksize=500_000,
        ):
            matching = chunk[
                chunk["vehicle_id"] == target_vehicle_id
            ]

            if not matching.empty:
                history_records.append(matching)

    if history_records:
        full_history = pd.concat(history_records, ignore_index=True)
        full_history = full_history.drop_duplicates()

        print("\nFull 2024 test history:")
        print(
            full_history.sort_values("test_date")
            .to_string(index=False)
        )
    else:
        print("No matching records found.")

    
    target_test_id = "777978475"

    print("\nOriginal results record for test 777978475:")
    print(
        results[results["test_id"] == target_test_id]
        .to_string(index=False)
    )

    print("\nOriginal failure-item records for test 777978475:")
    print(
        failures[failures["test_id"] == target_test_id]
        .to_string(index=False)
    )

    # Remove exact duplicate result rows.
    results = results.drop_duplicates()

    # Keep only test IDs with one consistent result record.
    result_counts = results.groupby("test_id").size()
    consistent_ids = result_counts[result_counts == 1].index

    results = results[
        results["test_id"].isin(consistent_ids)
    ].copy()

    # Restrict the analysis to Class 4 vehicles.
    class_4_results = results[
        results["test_class_id"] == "4"
    ].copy()

    print(f"\nClass 4 result records: {len(class_4_results):,}")

    # Link failure items to their MOT test results.
    class_4_failures = failures.merge(
        class_4_results[
            [
                "test_id",
                "test_class_id",
                "test_result",
                "test_type",
                "test_date",
            ]
        ],
        on="test_id",
        how="inner",
        validate="many_to_one",
    )

    # Remove repeated failure-item records using the
    # provisional deduplication key used in the earlier audit.
    deduplication_columns = [
        "test_id",
        "rfr_id",
        "rfr_type_code",
        "mot_test_rfr_location_type_id",
        "completed_date",
    ]

    class_4_failures = class_4_failures.drop_duplicates(
        subset=deduplication_columns
    )

    # Attach the defect descriptions and categories.
    class_4_failures = class_4_failures.merge(
        lookup[
            [
                "rfr_id",
                "test_class_id",
                "rfr_deficiency_category",
                "rfr_desc",
            ]
        ],
        on=["rfr_id", "test_class_id"],
        how="left",
        validate="many_to_one",
    )

    print(
        f"Unique Class 4 failure-item records: "
        f"{len(class_4_failures):,}"
    )

    print("\n1. Failure-item type distribution:")
    print(
        class_4_failures["rfr_type_code"]
        .value_counts(dropna=False)
        .sort_index()
    )

    print("\n2. Failure-item types by overall MOT outcome:")
    print(
        pd.crosstab(
            class_4_failures["test_result"],
            class_4_failures["rfr_type_code"],
            margins=True,
        )
    )

    print("\n3. Failure-item types by defect category:")
    print(
        pd.crosstab(
            class_4_failures["rfr_deficiency_category"],
            class_4_failures["rfr_type_code"],
            margins=True,
        )
    )

    print("\n4. Missing lookup descriptions:")
    print(
        class_4_failures[
            "rfr_deficiency_category"
        ].isna().sum()
    )

    print("\n5. Investigating inconsistent label combinations:")

    # Failure records marked F but linked to an overall pass.
    fail_items_with_pass = class_4_failures[
        (class_4_failures["rfr_type_code"] == "F")
        & (class_4_failures["test_result"] == "P")
    ]

    # PRS records linked to an overall fail.
    prs_items_with_fail = class_4_failures[
        (class_4_failures["rfr_type_code"] == "P")
        & (class_4_failures["test_result"] == "F")
    ]

    print("\nF items linked to an overall pass:")
    print(f"Records: {len(fail_items_with_pass):,}")
    print(
        f"Unique test IDs: "
        f"{fail_items_with_pass['test_id'].nunique():,}"
    )
    print(
        fail_items_with_pass[
            "rfr_deficiency_category"
        ].value_counts(dropna=False)
    )

    print("\nP items linked to an overall fail:")
    print(f"Records: {len(prs_items_with_fail):,}")
    print(
        f"Unique test IDs: "
        f"{prs_items_with_fail['test_id'].nunique():,}"
    )
    print(
        prs_items_with_fail[
            "rfr_deficiency_category"
        ].value_counts(dropna=False)
    )

    print("\nExample F items linked to an overall pass:")
    print(
        fail_items_with_pass[
            [
                "test_id",
                "rfr_id",
                "rfr_type_code",
                "test_result",
                "rfr_deficiency_category",
                "rfr_desc",
            ]
        ].head(10).to_string(index=False)
    )

    print("\nTest types for F items linked to an overall pass:")
    print(
        fail_items_with_pass["test_type"]
        .value_counts(dropna=False)
    )

    print("\nOverall test dates for these records:")
    print(
        fail_items_with_pass["test_date"]
        .value_counts(dropna=False)
        .sort_index()
    )

    print("\nComplete examples, including test context:")
    print(
        fail_items_with_pass[
            [
                "test_id",
                "test_date",
                "test_type",
                "test_result",
                "rfr_id",
                "rfr_type_code",
                "rfr_deficiency_category",
                "rfr_desc",
            ]
        ].head(20).to_string(index=False)
    )

    print("\nThe two NT records linked to an overall pass:")

    normal_test_exceptions = fail_items_with_pass[
        fail_items_with_pass["test_type"] == "NT"
    ]

    print(
        normal_test_exceptions[
            [
                "test_id",
                "test_date",
                "test_type",
                "test_result",
                "rfr_id",
                "rfr_type_code",
                "rfr_deficiency_category",
                "rfr_desc",
            ]
        ].to_string(index=False)
    )



    print("\nExample P items linked to an overall fail:")
    print(
        prs_items_with_fail[
            [
                "test_id",
                "rfr_id",
                "rfr_type_code",
                "test_result",
                "rfr_deficiency_category",
                "rfr_desc",
            ]
        ].head(10).to_string(index=False)
    )


    print("\nAudit complete.")


if __name__ == "__main__":
    main()
