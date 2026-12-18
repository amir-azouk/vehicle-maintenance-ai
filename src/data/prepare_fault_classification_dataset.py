
from pathlib import Path
import random

import duckdb
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MAPPING_FILE = PROJECT_ROOT / "data/processed/six_component_candidate_mapping.csv"
PARQUET_GLOB = PROJECT_ROOT / "data/processed/monthly_cache/class4_failures_*.parquet"
OUTPUT_DIR = PROJECT_ROOT / "data/processed/modeling"

DESCRIPTION_TRAIN_PROPORTION = 0.70
VEHICLE_TEST_PROPORTION = 0.20
MAX_EXAMPLES_PER_RFR = 10_000
RANDOM_SEED = 42


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    mapping = pd.read_csv(MAPPING_FILE)
    mapping = mapping[
        (mapping["include_in_model"] == "Yes")
        & mapping["fault_family"].notna()
    ].copy()

    mapping["rfr_id"] = mapping["rfr_id"].astype(str)
    mapping["description_key"] = (
        mapping["dvsa_defect_description"].str.strip().str.lower()
    )

    # Identify descriptions associated with multiple families.
    description_family_counts = (
        mapping.groupby("description_key")["fault_family"].nunique()
    )

    ambiguous_descriptions = set(
        description_family_counts[
            description_family_counts > 1
        ].index
    )

    unambiguous = mapping[
        ~mapping["description_key"].isin(ambiguous_descriptions)
    ].copy()

    # Retain families with at least two distinct descriptions.
    family_description_counts = (
        unambiguous.groupby("fault_family")["description_key"].nunique()
    )

    eligible_families = family_description_counts[
        family_description_counts >= 2
    ].index

    eligible_mapping = unambiguous[
        unambiguous["fault_family"].isin(eligible_families)
    ].copy()

    if len(eligible_families) != 34:
        raise ValueError(
            f"Expected 34 eligible families, found {len(eligible_families)}."
        )

    if eligible_mapping["rfr_id"].nunique() != 136:
        raise ValueError(
            "Expected 136 eligible RFR identifiers, found "
            f"{eligible_mapping['rfr_id'].nunique()}."
        )

    if eligible_mapping["rfr_id"].duplicated().any():
        raise ValueError("Duplicate RFR identifiers found in mapping.")

    # Split complete description groups within each family.
    rng = random.Random(RANDOM_SEED)
    description_rows = []

    for family, group in eligible_mapping.groupby("fault_family"):
        descriptions = sorted(group["description_key"].unique())
        rng.shuffle(descriptions)

        test_count = max(
            1,
            round(len(descriptions) * (1 - DESCRIPTION_TRAIN_PROPORTION))
        )
        test_count = min(test_count, len(descriptions) - 1)

        test_descriptions = set(descriptions[:test_count])

        for description in descriptions:
            description_rows.append({
                "fault_family": family,
                "description_key": description,
                "dataset_split": (
                    "test" if description in test_descriptions else "train"
                )
            })

    description_splits = pd.DataFrame(description_rows)

    eligible_mapping = eligible_mapping.merge(
        description_splits,
        on=["fault_family", "description_key"],
        how="inner",
        validate="many_to_one"
    )

    if len(eligible_mapping) != 136:
        raise ValueError("Some eligible RFR mappings were lost during splitting.")

    eligible_mapping.to_csv(
        OUTPUT_DIR / "eligible_fault_mapping.csv",
        index=False
    )

    description_splits.to_csv(
        OUTPUT_DIR / "description_split_manifest.csv",
        index=False
    )

    print("DESCRIPTION SPLIT")
    print("=" * 65)
    print(description_splits["dataset_split"].value_counts().to_string())
    print("Eligible families:", len(eligible_families))
    print("Eligible RFR identifiers:", eligible_mapping["rfr_id"].nunique())
    print("Unique descriptions:", len(description_splits))
    print("Ambiguous descriptions excluded:", len(ambiguous_descriptions))

    con = duckdb.connect()
    con.register("mapping_df", eligible_mapping)

    parquet_path = str(PARQUET_GLOB).replace("'", "''")

    query = f"""
    CREATE OR REPLACE TEMP TABLE sampled AS

    WITH deduplicated AS (
        SELECT
            test_id,
            vehicle_id,
            rfr_id,
            ANY_VALUE(rfr_desc) AS rfr_desc,
            ANY_VALUE(make) AS make,
            ANY_VALUE(model) AS model,
            ANY_VALUE(test_type) AS test_type
        FROM read_parquet('{parquet_path}')
        WHERE vehicle_id IS NOT NULL
          AND rfr_id IN (SELECT rfr_id FROM mapping_df)
        GROUP BY test_id, vehicle_id, rfr_id
    ),

    labelled AS (
        SELECT
            d.test_id,
            d.vehicle_id,
            d.rfr_id,
            d.rfr_desc,
            d.make,
            d.model,
            d.test_type,
            m.component_category,
            m.fault_family,
            m.description_key,
            m.dataset_split
        FROM deduplicated d
        INNER JOIN mapping_df m
            ON d.rfr_id = m.rfr_id
    ),

    vehicle_partitioned AS (
        SELECT
            *,
            CASE
                WHEN HASH(CAST(vehicle_id AS VARCHAR)) % 5 = 0 THEN 'test'
                ELSE 'train'
            END AS vehicle_split
        FROM labelled
    ),

    eligible_records AS (
        SELECT *
        FROM vehicle_partitioned
        WHERE dataset_split = vehicle_split
    ),

    ranked AS (
        SELECT
            *,
            ROW_NUMBER() OVER (
                PARTITION BY rfr_id
                ORDER BY MD5(CAST(test_id AS VARCHAR)), test_id
            ) AS sample_rank
        FROM eligible_records
    )

    SELECT
        test_id,
        vehicle_id,
        rfr_id,
        rfr_desc,
        description_key,
        component_category,
        fault_family,
        make,
        model,
        test_type,
        dataset_split
    FROM ranked
    WHERE sample_rank <= {MAX_EXAMPLES_PER_RFR}
    """

    print("\nPreparing deduplicated and sampled dataset...")
    print("This may take several minutes.")

    con.execute(query)

    train_path = OUTPUT_DIR / "fault_classification_train.parquet"
    test_path = OUTPUT_DIR / "fault_classification_test.parquet"

    for split, output_path in [
        ("train", train_path),
        ("test", test_path)
    ]:
        safe_path = str(output_path).replace("'", "''")
        con.execute(f"""
            COPY (
                SELECT * FROM sampled
                WHERE dataset_split = '{split}'
            )
            TO '{safe_path}'
            (FORMAT PARQUET, COMPRESSION ZSTD)
        """)

    summary = con.execute("""
        SELECT
            dataset_split,
            COUNT(*) AS examples,
            COUNT(DISTINCT test_id) AS distinct_tests,
            COUNT(DISTINCT vehicle_id) AS distinct_vehicles,
            COUNT(DISTINCT rfr_id) AS rfr_labels,
            COUNT(DISTINCT description_key) AS descriptions,
            COUNT(DISTINCT fault_family) AS fault_families
        FROM sampled
        GROUP BY dataset_split
        ORDER BY dataset_split
    """).df()

    overlap_queries = {
        "vehicles": """
            SELECT COUNT(*) FROM (
                SELECT DISTINCT vehicle_id FROM sampled
                WHERE dataset_split = 'train'
            ) a
            INNER JOIN (
                SELECT DISTINCT vehicle_id FROM sampled
                WHERE dataset_split = 'test'
            ) b USING (vehicle_id)
        """,
        "RFR identifiers": """
            SELECT COUNT(*) FROM (
                SELECT DISTINCT rfr_id FROM sampled
                WHERE dataset_split = 'train'
            ) a
            INNER JOIN (
                SELECT DISTINCT rfr_id FROM sampled
                WHERE dataset_split = 'test'
            ) b USING (rfr_id)
        """,
        "descriptions": """
            SELECT COUNT(*) FROM (
                SELECT DISTINCT description_key FROM sampled
                WHERE dataset_split = 'train'
            ) a
            INNER JOIN (
                SELECT DISTINCT description_key FROM sampled
                WHERE dataset_split = 'test'
            ) b USING (description_key)
        """
    }

    overlaps = {
        name: con.execute(query).fetchone()[0]
        for name, query in overlap_queries.items()
    }

    family_summary = con.execute("""
        SELECT
            dataset_split,
            component_category,
            fault_family,
            COUNT(*) AS examples,
            COUNT(DISTINCT rfr_id) AS rfr_labels,
            COUNT(DISTINCT description_key) AS descriptions,
            COUNT(DISTINCT vehicle_id) AS distinct_vehicles
        FROM sampled
        GROUP BY dataset_split, component_category, fault_family
        ORDER BY dataset_split, component_category, fault_family
    """).df()

    family_summary.to_csv(
        OUTPUT_DIR / "fault_classification_family_distribution.csv",
        index=False
    )

    print("\nDATASET SUMMARY")
    print("=" * 85)
    print(summary.to_string(index=False))

    print("\nOVERLAP VALIDATION")
    print("=" * 65)

    for name, count in overlaps.items():
        print(f"Shared {name} between training and testing: {count}")

        if count != 0:
            raise ValueError(f"{name} leakage detected.")

    if set(summary["dataset_split"]) != {"train", "test"}:
        raise ValueError("Training or testing dataset is empty.")

    if not (summary["fault_families"] == 34).all():
        raise ValueError("Not all 34 eligible families appear in both datasets.")

    print("\nOUTPUT FILES")
    print("=" * 65)
    print(train_path)
    print(test_path)
    print(OUTPUT_DIR / "eligible_fault_mapping.csv")
    print(OUTPUT_DIR / "description_split_manifest.csv")
    print(OUTPUT_DIR / "fault_classification_family_distribution.csv")

    print("\nDataset preparation completed successfully.")

    con.close()


if __name__ == "__main__":
    main()
