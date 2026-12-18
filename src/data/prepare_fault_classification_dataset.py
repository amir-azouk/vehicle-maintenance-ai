from pathlib import Path
import random

import duckdb
import pandas as pd


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MAPPING_FILE = (
    PROJECT_ROOT / "data/processed/six_component_candidate_mapping.csv"
)

PARQUET_GLOB = (
    PROJECT_ROOT / "data/processed/monthly_cache/class4_failures_*.parquet"
)

OUTPUT_DIR = PROJECT_ROOT / "data/processed/modeling"

RFR_TRAIN_PROPORTION = 0.70
VEHICLE_TEST_PROPORTION = 0.20
MAX_EXAMPLES_PER_RFR = 10_000
RANDOM_SEED = 42


# ---------------------------------------------------------
# Prepare and validate the RFR mapping
# ---------------------------------------------------------

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    mapping = pd.read_csv(MAPPING_FILE)

    mapping = mapping[
        (mapping["include_in_model"] == "Yes")
        & mapping["fault_family"].notna()
    ].copy()

    mapping["rfr_id"] = mapping["rfr_id"].astype(str)

    family_counts = (
        mapping.groupby("fault_family")["rfr_id"]
        .nunique()
    )

    eligible_families = family_counts[
        family_counts >= 2
    ].index

    eligible_mapping = mapping[
        mapping["fault_family"].isin(eligible_families)
    ].copy()

    if len(eligible_families) != 40:
        raise ValueError(
            f"Expected 40 eligible families, found {len(eligible_families)}."
        )

    if eligible_mapping["rfr_id"].nunique() != 182:
        raise ValueError(
            "Expected 182 eligible RFR identifiers, found "
            f"{eligible_mapping['rfr_id'].nunique()}."
        )

    if eligible_mapping["rfr_id"].duplicated().any():
        raise ValueError(
            "An RFR identifier appears more than once in the mapping."
        )

    # -----------------------------------------------------
    # Split RFR identifiers within each fault family
    # -----------------------------------------------------

    rng = random.Random(RANDOM_SEED)
    split_rows = []

    for family, group in eligible_mapping.groupby("fault_family"):
        rfr_ids = sorted(group["rfr_id"].tolist())
        rng.shuffle(rfr_ids)

        test_count = max(
            1,
            round(len(rfr_ids) * (1 - RFR_TRAIN_PROPORTION))
        )

        test_count = min(test_count, len(rfr_ids) - 1)

        test_ids = set(rfr_ids[:test_count])

        for rfr_id in rfr_ids:
            split_rows.append({
                "rfr_id": rfr_id,
                "fault_family": family,
                "rfr_split": (
                    "test" if rfr_id in test_ids else "train"
                )
            })

    rfr_splits = pd.DataFrame(split_rows)

    eligible_mapping = eligible_mapping.merge(
        rfr_splits[["rfr_id", "rfr_split"]],
        on="rfr_id",
        how="inner",
        validate="one_to_one"
    )

    manifest_path = OUTPUT_DIR / "rfr_split_manifest.csv"
    rfr_splits.sort_values(
        ["fault_family", "rfr_split", "rfr_id"]
    ).to_csv(manifest_path, index=False)

    print("RFR SPLIT")
    print("=" * 65)
    print(rfr_splits["rfr_split"].value_counts().to_string())
    print(
        "\nEligible families:",
        eligible_mapping["fault_family"].nunique()
    )

    # -----------------------------------------------------
    # Connect to DuckDB and register the mapping
    # -----------------------------------------------------

    con = duckdb.connect()

    con.register("mapping_df", eligible_mapping)

    parquet_path = str(PARQUET_GLOB).replace("'", "''")

    # -----------------------------------------------------
    # Deduplicate, label, split vehicles and sample
    # -----------------------------------------------------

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
          AND rfr_id IN (
              SELECT rfr_id FROM mapping_df
          )
        GROUP BY
            test_id,
            vehicle_id,
            rfr_id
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
            m.rfr_split
        FROM deduplicated d
        INNER JOIN mapping_df m
            ON d.rfr_id = m.rfr_id
    ),

    vehicle_partitioned AS (
        SELECT
            *,
            CASE
                WHEN hash(CAST(vehicle_id AS VARCHAR)) % 5 = 0
                    THEN 'test'
                ELSE 'train'
            END AS vehicle_split
        FROM labelled
    ),

    eligible_records AS (
        SELECT *
        FROM vehicle_partitioned
        WHERE
            (rfr_split = 'train' AND vehicle_split = 'train')
            OR
            (rfr_split = 'test' AND vehicle_split = 'test')
    ),

    ranked AS (
        SELECT
            *,
            ROW_NUMBER() OVER (
                PARTITION BY rfr_id
                ORDER BY
                    hash(CAST(test_id AS VARCHAR)),
                    test_id
            ) AS sample_rank
        FROM eligible_records
    )

    SELECT
        test_id,
        vehicle_id,
        rfr_id,
        rfr_desc,
        component_category,
        fault_family,
        make,
        model,
        test_type,
        rfr_split AS dataset_split
    FROM ranked
    WHERE sample_rank <= {MAX_EXAMPLES_PER_RFR}
    """

    print("\nPreparing deduplicated and sampled dataset...")
    print("This may take several minutes.")

    con.execute(query)

    # -----------------------------------------------------
    # Export training and testing datasets
    # -----------------------------------------------------

    train_path = OUTPUT_DIR / "fault_classification_train.parquet"
    test_path = OUTPUT_DIR / "fault_classification_test.parquet"

    con.execute(f"""
        COPY (
            SELECT *
            FROM sampled
            WHERE dataset_split = 'train'
        )
        TO '{str(train_path).replace("'", "''")}'
        (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    con.execute(f"""
        COPY (
            SELECT *
            FROM sampled
            WHERE dataset_split = 'test'
        )
        TO '{str(test_path).replace("'", "''")}'
        (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    # -----------------------------------------------------
    # Validate the resulting datasets
    # -----------------------------------------------------

    summary = con.execute("""
        SELECT
            dataset_split,
            COUNT(*) AS examples,
            COUNT(DISTINCT test_id) AS distinct_tests,
            COUNT(DISTINCT vehicle_id) AS distinct_vehicles,
            COUNT(DISTINCT rfr_id) AS rfr_labels,
            COUNT(DISTINCT fault_family) AS fault_families
        FROM sampled
        GROUP BY dataset_split
        ORDER BY dataset_split
    """).df()

    vehicle_overlap = con.execute("""
        SELECT COUNT(*)
        FROM (
            SELECT DISTINCT vehicle_id
            FROM sampled
            WHERE dataset_split = 'train'
        ) a
        INNER JOIN (
            SELECT DISTINCT vehicle_id
            FROM sampled
            WHERE dataset_split = 'test'
        ) b USING (vehicle_id)
    """).fetchone()[0]

    rfr_overlap = con.execute("""
        SELECT COUNT(*)
        FROM (
            SELECT DISTINCT rfr_id
            FROM sampled
            WHERE dataset_split = 'train'
        ) a
        INNER JOIN (
            SELECT DISTINCT rfr_id
            FROM sampled
            WHERE dataset_split = 'test'
        ) b USING (rfr_id)
    """).fetchone()[0]

    family_summary = con.execute("""
        SELECT
            dataset_split,
            component_category,
            fault_family,
            COUNT(*) AS examples,
            COUNT(DISTINCT rfr_id) AS rfr_labels,
            COUNT(DISTINCT vehicle_id) AS distinct_vehicles
        FROM sampled
        GROUP BY
            dataset_split,
            component_category,
            fault_family
        ORDER BY
            dataset_split,
            component_category,
            fault_family
    """).df()

    family_summary.to_csv(
        OUTPUT_DIR / "fault_classification_family_distribution.csv",
        index=False
    )

    print("\nDATASET SUMMARY")
    print("=" * 80)
    print(summary.to_string(index=False))

    print("\nOVERLAP VALIDATION")
    print("=" * 65)
    print("Shared vehicles between training and testing:", vehicle_overlap)
    print("Shared RFR identifiers between training and testing:", rfr_overlap)

    if vehicle_overlap != 0:
        raise ValueError("Vehicle leakage detected.")

    if rfr_overlap != 0:
        raise ValueError("RFR leakage detected.")

    if set(summary["dataset_split"]) != {"train", "test"}:
        raise ValueError("Training or testing dataset is empty.")

    if not (summary["fault_families"] == 40).all():
        raise ValueError("Not all 40 eligible families appear in both datasets.")

    print("\nOUTPUT FILES")
    print("=" * 65)
    print(train_path)
    print(test_path)
    print(manifest_path)
    print(OUTPUT_DIR / "fault_classification_family_distribution.csv")

    print("\nDataset preparation completed successfully.")

    con.close()


if __name__ == "__main__":
    main()
