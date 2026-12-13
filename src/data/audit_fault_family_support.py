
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
    / "data/processed/fault_family_support_2024.csv"
)


def main():
    mapping = pd.read_csv(MAPPING_PATH)

    mapping = mapping[
        mapping["include_in_model"].astype(str).str.strip().str.lower()
        == "yes"
    ][["rfr_id", "component_category", "fault_family"]].copy()

    mapping["rfr_id"] = mapping["rfr_id"].astype("int64")

    con = duckdb.connect()
    con.register("fault_mapping", mapping)

    query = """
        SELECT
            m.component_category,
            m.fault_family,
            COUNT(DISTINCT d.test_id) AS distinct_tests,
            COUNT(DISTINCT d.vehicle_id) AS distinct_vehicles,
            COUNT(*) AS defect_records,
            COUNT(DISTINCT d.rfr_id) AS rfr_label_count
        FROM read_parquet(?) AS d
        INNER JOIN fault_mapping AS m
            ON d.rfr_id = m.rfr_id
        GROUP BY
            m.component_category,
            m.fault_family
        ORDER BY
            CASE m.component_category
                WHEN 'Brakes' THEN 1
                WHEN 'Suspension' THEN 2
                WHEN 'Tyres' THEN 3
                ELSE 4
            END,
            distinct_tests DESC
    """

    results = con.execute(
        query, [PARQUET_GLOB]
    ).fetchdf()

    results.to_csv(OUTPUT_PATH, index=False)

    print("\nFAULT FAMILY SUPPORT")
    print(results.to_string(index=False))

    print(f"\nSaved to: {OUTPUT_PATH}")

    con.close()


if __name__ == "__main__":
    main()
