
from pathlib import Path

import duckdb
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MAPPING_PATH = (
    PROJECT_ROOT
    / "data/processed/candidate_fault_label_mapping_proposed.csv"
)

PARQUET_GLOB = str(
    PROJECT_ROOT
    / "data/processed/monthly_cache/class4_failures_*.parquet"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data/processed/individual_fault_label_support_2024.csv"
)


def main():
    mapping = pd.read_csv(MAPPING_PATH)

    mapping = mapping[
        mapping["include_in_model"].astype(str).str.strip().str.lower()
        == "yes"
    ][
        [
            "rfr_id",
            "component_category",
            "fault_family",
            "dvsa_defect_description",
            "dvsa_inspection_item",
        ]
    ].copy()

    mapping["rfr_id"] = mapping["rfr_id"].astype("int64")

    con = duckdb.connect()
    con.register("fault_mapping", mapping)

    query = """
        WITH label_support AS (
            SELECT
                m.component_category,
                m.fault_family,
                m.rfr_id,
                m.dvsa_defect_description,
                m.dvsa_inspection_item,
                COUNT(DISTINCT d.test_id) AS distinct_tests,
                COUNT(DISTINCT d.vehicle_id) AS distinct_vehicles,
                COUNT(*) AS defect_records
            FROM read_parquet(?) AS d
            INNER JOIN fault_mapping AS m
                ON d.rfr_id = m.rfr_id
            GROUP BY
                m.component_category,
                m.fault_family,
                m.rfr_id,
                m.dvsa_defect_description,
                m.dvsa_inspection_item
        ),
        family_support AS (
            SELECT
                m.component_category,
                m.fault_family,
                COUNT(DISTINCT d.test_id) AS family_distinct_tests
            FROM read_parquet(?) AS d
            INNER JOIN fault_mapping AS m
                ON d.rfr_id = m.rfr_id
            GROUP BY
                m.component_category,
                m.fault_family
        )
        SELECT
            l.*,
            f.family_distinct_tests,
            ROUND(
                100.0 * l.distinct_tests
                / NULLIF(f.family_distinct_tests, 0),
                2
            ) AS percentage_of_family_tests
        FROM label_support AS l
        INNER JOIN family_support AS f
            ON l.component_category = f.component_category
            AND l.fault_family = f.fault_family
        ORDER BY
            l.component_category,
            l.fault_family,
            l.distinct_tests DESC
    """

    results = con.execute(
        query, [PARQUET_GLOB, PARQUET_GLOB]
    ).fetchdf()

    results.to_csv(OUTPUT_PATH, index=False)

    print("\nINDIVIDUAL FAULT LABEL SUPPORT")
    print(f"Total labels analysed: {len(results)}")
    print("\nLowest-supported labels:")
    print(
        results.sort_values("distinct_tests")
        .head(20)
        .to_string(index=False)
    )

    print(f"\nSaved to: {OUTPUT_PATH}")

    con.close()


if __name__ == "__main__":
    main()
