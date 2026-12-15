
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

OUTPUT_DIR = PROJECT_ROOT / "data/processed"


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
        WITH test_families AS (
            SELECT DISTINCT
                d.test_id,
                d.vehicle_id,
                m.component_category,
                m.fault_family
            FROM read_parquet(?) AS d
            INNER JOIN fault_mapping AS m
                ON d.rfr_id = m.rfr_id
        ),
        test_counts AS (
            SELECT
                test_id,
                COUNT(DISTINCT fault_family) AS family_count,
                COUNT(DISTINCT component_category) AS component_count
            FROM test_families
            GROUP BY test_id
        )
        SELECT
            family_count,
            COUNT(*) AS distinct_tests,
            SUM(
                CASE WHEN component_count = 3 THEN 1 ELSE 0 END
            ) AS tests_with_all_three_components
        FROM test_counts
        GROUP BY family_count
        ORDER BY family_count
    """

    distribution = con.execute(
        query, [PARQUET_GLOB]
    ).fetchdf()

    distribution.to_csv(
        OUTPUT_DIR / "fault_family_count_per_test_2024.csv",
        index=False,
    )

    print("\nFAULT FAMILIES PER MOT TEST")
    print(distribution.to_string(index=False))

    combinations_query = """
        WITH test_families AS (
            SELECT DISTINCT
                d.test_id,
                m.fault_family
            FROM read_parquet(?) AS d
            INNER JOIN fault_mapping AS m
                ON d.rfr_id = m.rfr_id
        ),
        combinations AS (
            SELECT
                test_id,
                STRING_AGG(
                    fault_family,
                    ' + ' ORDER BY fault_family
                ) AS family_combination
            FROM test_families
            GROUP BY test_id
        )
        SELECT
            family_combination,
            COUNT(*) AS distinct_tests
        FROM combinations
        GROUP BY family_combination
        ORDER BY distinct_tests DESC
        LIMIT 20
    """

    combinations = con.execute(
        combinations_query, [PARQUET_GLOB]
    ).fetchdf()

    combinations.to_csv(
        OUTPUT_DIR / "top_fault_family_combinations_2024.csv",
        index=False,
    )

    print("\nTOP 20 FAULT FAMILY COMBINATIONS")
    print(combinations.to_string(index=False))

    print("\nSaved both analysis files.")

    con.close()


if __name__ == "__main__":
    main()
