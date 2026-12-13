
from pathlib import Path

import pandas as pd
import json


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_FOLDER = (
    PROJECT_ROOT / "data/raw/MOT testing data results (2024)"
)

FAILURES_FOLDER = (
    PROJECT_ROOT / "data/raw/MOT Testing data failure item (2024)"
)

LOOKUP_PATH = (
    PROJECT_ROOT / "data/raw/item_detail_latest.csv"
)

ITEM_GROUP_PATH = (
    PROJECT_ROOT / "data/raw/MOT lookup tables/item_group.csv"
)

OUTPUT_FOLDER = PROJECT_ROOT / "data/processed"
CACHE_FOLDER = OUTPUT_FOLDER / "monthly_cache"

CACHE_VERSION = 3


def get_cache_signature(source_paths):
    return {
        str(path.relative_to(PROJECT_ROOT)): {
            "size": path.stat().st_size,
            "modified_ns": path.stat().st_mtime_ns,
        }
        for path in source_paths
    }


def load_month_cache(cache_path, manifest_path, source_paths):
    if not cache_path.exists() or not manifest_path.exists():
        return None

    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, json.JSONDecodeError):
        return None

    if manifest.get("cache_version") != CACHE_VERSION:
        return None

    if manifest.get("sources") != get_cache_signature(source_paths):
        return None

    data = pd.read_parquet(cache_path)
    class4_test_count = manifest["class4_test_count"]

    return data, class4_test_count


def save_month_cache(
    data,
    cache_path,
    manifest_path,
    source_paths,
    class4_test_count,
):
    data.to_parquet(cache_path, index=False)

    manifest = {
        "cache_version": CACHE_VERSION,
        "sources": get_cache_signature(source_paths),
        "class4_test_count": int(class4_test_count),
    }

    manifest_path.write_text(json.dumps(manifest, indent=2))


def main():
    CACHE_FOLDER.mkdir(parents=True, exist_ok=True)

    print("Loading MOT defect lookup table...")

    lookup = pd.read_csv(
        LOOKUP_PATH,
        sep=",",
        dtype="string",
        usecols=[
            "rfr_id",
            "test_class_id",
            "rfr_deficiency_category",
            "rfr_desc",
            "test_item_id",
            "test_item_set_section_id",
        ],
    )

    print("Loading Class 4 inspection categories...")

    item_groups = pd.read_csv(
        ITEM_GROUP_PATH,
        sep="|",
        dtype="string",
        usecols=[
            "test_class_id",
            "parent_id",
            "test_item_id",
            "item_name",
        ],
    )

    root_categories = item_groups[
        (item_groups["test_class_id"] == "4")
        & (item_groups["parent_id"] == "0")
    ][
        ["test_item_id", "item_name"]
    ].rename(
        columns={
            "test_item_id": "test_item_set_section_id",
            "item_name": "component_category",
        }
    )

    monthly_outcomes = []
    monthly_categories = []
    monthly_summary = []
    monthly_unmatched = []
    monthly_components = []
    monthly_rfr_diagnostics = []
    monthly_rfr_test_counts = []

    deduplication_columns = [
        "test_id",
        "rfr_id",
        "rfr_type_code",
        "mot_test_rfr_location_type_id",
        "completed_date",
    ]

    for month_number in range(1, 13):
        month = f"{month_number:02d}"

        print(f"\nProcessing month {month}/2024...")

        results_path = (
            RESULTS_FOLDER / f"test_result_2024{month}.csv"
        )

        failures_path = (
            FAILURES_FOLDER / f"test_item_2024{month}.csv"
        )

        cache_path = CACHE_FOLDER / f"class4_failures_2024{month}.parquet"
        manifest_path = CACHE_FOLDER / f"class4_failures_2024{month}.json"

        source_paths = [
            results_path,
            failures_path,
            LOOKUP_PATH,
            ITEM_GROUP_PATH,
        ]

        cached_data = load_month_cache(
            cache_path,
            manifest_path,
            source_paths,
        )

        if cached_data is not None:
            print("Loading processed monthly data from cache...")

            class_4_failures, class4_test_count = cached_data

        else:
            print("Processing raw monthly CSV files...")

            results = pd.read_csv(
                results_path,
                sep=",",
                escapechar="\\",
                dtype="string",
            )

            failures = pd.read_csv(
                failures_path,
                sep=",",
                dtype="string",
                usecols=[
                    "test_id",
                    "rfr_id",
                    "rfr_type_code",
                    "mot_test_rfr_location_type_id",
                    "dangerous_mark",
                    "completed_date",
                ],
            )

            # Remove repeated header rows.
            results = results[
                results["test_id"] != "test_id"
            ].copy()

            failures = failures[
                failures["test_id"] != "test_id"
            ].copy()

            # Remove exact duplicate result rows.
            results = results.drop_duplicates()

            # Exclude test IDs with conflicting result records.
            result_counts = results.groupby("test_id").size()

            consistent_ids = result_counts[
                result_counts == 1
            ].index

            results = results[
                results["test_id"].isin(consistent_ids)
            ].copy()

            # Restrict to Class 4 vehicles.
            class_4_results = results[
                results["test_class_id"] == "4"
            ].copy()

            class4_test_count = class_4_results["test_id"].nunique()

            # Link failure items to their MOT results.
            class_4_failures = failures.merge(
                class_4_results[
                    [
                        "test_id",
                        "vehicle_id",
                        "test_class_id",
                        "test_result",
                        "test_type",
                        "test_date",
                        "make",
                        "model",
                    ]
                ],
                on="test_id",
                how="inner",
                validate="many_to_one",
            )

            # Apply the same provisional deduplication key.
            class_4_failures = class_4_failures.drop_duplicates(
                subset=deduplication_columns
            )

            # Attach official defect descriptions and categories.
            class_4_failures = class_4_failures.merge(
                lookup[
                    [
                        "rfr_id",
                        "test_class_id",
                        "rfr_deficiency_category",
                        "rfr_desc",
                        "test_item_id",
                        "test_item_set_section_id",
                    ]
                ],
                on=["rfr_id", "test_class_id"],
                how="left",
                validate="many_to_one",
                indicator=True,
            )

            # Attach the top-level Class 4 inspection category.
            class_4_failures = class_4_failures.merge(
                root_categories,
                on="test_item_set_section_id",
                how="left",
                validate="many_to_one",
            )

            # Remove columns no longer required after processing.
            class_4_failures = class_4_failures.drop(
                columns=["completed_date", "test_item_id"]
            )

            save_month_cache(
                class_4_failures,
                cache_path,
                manifest_path,
                source_paths,
                class4_test_count,
            )

            print("Saved processed monthly data to cache.")

        # Identify records with no matching lookup entry.
        unmatched_lookup = class_4_failures[
            class_4_failures["_merge"] == "left_only"
        ]

        # Identify records that matched the lookup table
        # but have no recorded deficiency category.
        missing_categories = class_4_failures[
            (class_4_failures["_merge"] == "both")
            & (class_4_failures["rfr_deficiency_category"].isna())
        ]

        # Preserve records that could not be matched to the lookup.
        if not unmatched_lookup.empty:
            unmatched_records = unmatched_lookup[
                [
                    "test_id",
                    "test_date",
                    "make",
                    "model",
                    "test_class_id",
                    "test_result",
                    "rfr_id",
                    "rfr_type_code",
                    "mot_test_rfr_location_type_id",
                    "dangerous_mark",
                ]
            ].copy()

            unmatched_records["month"] = month
            monthly_unmatched.append(unmatched_records)

        # Report unmatched lookup records.
        if not unmatched_lookup.empty:
            print(
                f"\nWARNING: {len(unmatched_lookup):,} "
                "records have no matching lookup entry."
            )

            print("\nUnmatched records by RFR ID:")
            print(
                unmatched_lookup["rfr_id"]
                .value_counts(dropna=False)
                .head(20)
            )

            print("\nUnmatched RFR and test class combinations:")
            print(
                unmatched_lookup[
                    ["rfr_id", "test_class_id"]
                ]
                .value_counts(dropna=False)
                .head(20)
            )

            print("\nUnmatched records by failure-item type:")
            print(
                unmatched_lookup["rfr_type_code"]
                .value_counts(dropna=False)
            )

        # Report matched records with missing categories.
        if not missing_categories.empty:
            print(
                f"\nWARNING: {len(missing_categories):,} "
                "matched records have no deficiency category."
            )

            print(
                "\nMatched records with missing categories by RFR ID:"
            )

            print(
                missing_categories["rfr_id"]
                .value_counts(dropna=False)
                .head(20)
            )

        # Count failure-item types against overall MOT outcomes.
        outcome_counts = (
            class_4_failures
            .groupby(
                ["test_result", "rfr_type_code"],
                dropna=False,
            )
            .size()
            .reset_index(name="records")
        )

        outcome_counts["month"] = month
        monthly_outcomes.append(outcome_counts)

        # Count failure-item types against defect categories.
        category_counts = (
            class_4_failures
            .groupby(
                [
                    "rfr_deficiency_category",
                    "rfr_type_code",
                ],
                dropna=False,
            )
            .size()
            .reset_index(name="records")
        )

        category_counts["month"] = month
        monthly_categories.append(category_counts)

        # Count records by top-level inspection category.
        component_counts = (
            class_4_failures[
                class_4_failures["component_category"].notna()
            ]
            .groupby(
                [
                    "test_item_set_section_id",
                    "component_category",
                    "rfr_type_code",
                    "rfr_deficiency_category",
                ],
                dropna=False,
            )
            .size()
            .reset_index(name="records")
        )

        component_counts["month"] = month
        monthly_components.append(component_counts)

        # Investigate individual RFR definitions and their
        # relationship with recorded MOT item types.
        rfr_diagnostics = (
            class_4_failures[
                class_4_failures["component_category"].notna()
            ]
            .groupby(
                [
                    "rfr_id",
                    "rfr_desc",
                    "component_category",
                    "rfr_type_code",
                    "rfr_deficiency_category",
                    "test_result",
                    "test_type",
                ],
                dropna=False,
            )
            .agg(
                records=("test_id", "size"),
                unique_tests=("test_id", "nunique"),
            )
            .reset_index()
        )

        rfr_diagnostics["month"] = month
        monthly_rfr_diagnostics.append(rfr_diagnostics)

        # Count records and distinct MOT tests for each RFR
        # definition, regardless of record type or test outcome.
        rfr_test_counts = (
            class_4_failures[
                class_4_failures["component_category"].notna()
            ]
            .groupby(
                [
                    "rfr_id",
                    "rfr_desc",
                    "component_category",
                ],
                dropna=False,
            )
            .agg(
                records=("test_id", "size"),
                unique_tests=("test_id", "nunique"),
            )
            .reset_index()
        )

        rfr_test_counts["month"] = month
        monthly_rfr_test_counts.append(rfr_test_counts)

        # Record monthly dataset quality statistics.
        monthly_summary.append({
            "month": month,
            "class_4_test_ids": class4_test_count,
            "unique_failure_records": len(class_4_failures),
            "F_items_with_pass": len(
                class_4_failures[
                    (class_4_failures["rfr_type_code"] == "F")
                    & (class_4_failures["test_result"] == "P")
                ]
            ),
            "P_items_with_fail": len(
                class_4_failures[
                    (class_4_failures["rfr_type_code"] == "P")
                    & (class_4_failures["test_result"] == "F")
                ]
            ),
            "missing_lookup_categories": (
                class_4_failures[
                    "rfr_deficiency_category"
                ].isna().sum()
            ),
            "unmatched_lookup_records": len(unmatched_lookup),
            "matched_missing_categories": len(missing_categories),
        })

        print(
            f"Class 4 tests: {class4_test_count:,}"
        )

        print(
            f"Unique failure records: "
            f"{len(class_4_failures):,}"
        )

        print(
            f"F items with overall pass: "
            f"{monthly_summary[-1]['F_items_with_pass']:,}"
        )

        print(
            f"P items with overall fail: "
            f"{monthly_summary[-1]['P_items_with_fail']:,}"
        )

        print(
            f"Unmatched lookup records: "
            f"{len(unmatched_lookup):,}"
        )

        print(
            f"Matched records with missing categories: "
            f"{len(missing_categories):,}"
        )

    # Combine the monthly results.
    outcomes_df = pd.concat(
        monthly_outcomes,
        ignore_index=True,
    )

    categories_df = pd.concat(
        monthly_categories,
        ignore_index=True,
    )

    summary_df = pd.DataFrame(monthly_summary)

    components_df = pd.concat(
        monthly_components,
        ignore_index=True,
    )

    rfr_diagnostics_df = pd.concat(
        monthly_rfr_diagnostics,
        ignore_index=True,
    )

    # Combine monthly counts into full-year RFR frequencies.
    rfr_diagnostics_df = (
        rfr_diagnostics_df
        .groupby(
            [
                "rfr_id",
                "rfr_desc",
                "component_category",
                "rfr_type_code",
                "rfr_deficiency_category",
                "test_result",
                "test_type",
            ],
            dropna=False,
            as_index=False,
        )[["records", "unique_tests"]]
        .sum()
    )

    # Combine monthly counts into full-year RFR totals.
    # These counts are independent of record type, overall
    # MOT result and test type.
    rfr_test_counts_df = pd.concat(
        monthly_rfr_test_counts,
        ignore_index=True,
    )

    rfr_test_counts_df = (
        rfr_test_counts_df
        .groupby(
            [
                "rfr_id",
                "rfr_desc",
                "component_category",
            ],
            dropna=False,
            as_index=False,
        )[["records", "unique_tests"]]
        .sum()
    )

    full_year_components_df = (
        components_df
        .groupby(
            [
                "test_item_set_section_id",
                "component_category",
                "rfr_type_code",
                "rfr_deficiency_category",
            ],
            as_index=False,
            dropna=False,
        )["records"]
        .sum()
        .sort_values("records", ascending=False)
    )

    if monthly_unmatched:
        unmatched_df = pd.concat(
            monthly_unmatched,
            ignore_index=True,
        )
    else:
        unmatched_df = pd.DataFrame(
            columns=[
                "test_id",
                "test_date",
                "make",
                "model",
                "test_class_id",
                "test_result",
                "rfr_id",
                "rfr_type_code",
                "mot_test_rfr_location_type_id",
                "dangerous_mark",
                "month",
            ]
        )

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    outcomes_df.to_csv(
        OUTPUT_FOLDER / "class4_label_outcomes_2024.csv",
        index=False,
    )

    categories_df.to_csv(
        OUTPUT_FOLDER / "class4_label_categories_2024.csv",
        index=False,
    )

    summary_df.to_csv(
        OUTPUT_FOLDER / "class4_label_summary_2024.csv",
        index=False,
    )

    unmatched_df.to_csv(
        OUTPUT_FOLDER / "class4_unmatched_lookup_records_2024.csv",
        index=False,
    )

    components_df.to_csv(
        OUTPUT_FOLDER / "class4_component_categories_monthly_2024.csv",
        index=False,
    )

    full_year_components_df.to_csv(
        OUTPUT_FOLDER / "class4_component_categories_2024.csv",
        index=False,
    )

    rfr_diagnostics_df.to_csv(
        OUTPUT_FOLDER / "class4_rfr_type_diagnostics_2024.csv",
        index=False,
    )

    rfr_test_counts_df.to_csv(
        OUTPUT_FOLDER / "class4_rfr_unique_tests_2024.csv",
        index=False,
    )

    print("\nFull-year audit summary:")
    print(summary_df.to_string(index=False))

    print("\nSaved audit results to data/processed/")
    print("Audit complete.")


if __name__ == "__main__":
    main()
