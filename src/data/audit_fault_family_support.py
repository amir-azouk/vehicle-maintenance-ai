
from pathlib import Path

import duckdb
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MAPPING_PATH = (
    PROJECT_ROOT
    / "data/processed/six_component_candidate_mapping.csv"
)

PARQUET_GLOB = str(
    PROJECT_ROOT
    / "data/processed/monthly_cache/class4_failures_*.parquet"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data/processed/six_component_fault_family_support_2024.csv"
)


COMPONENT_ORDER = {
    "Brakes": 1,
    "Suspension": 2,
    "Tyres": 3,
    "Lighting": 4,
    "Steering": 5,
    "Visibility": 6,
}


def main():

    # =========================================================
    # LOAD AND VALIDATE CANDIDATE MAPPING
    # =========================================================

    mapping = pd.read_csv(MAPPING_PATH)

    mapping = mapping[
        mapping["include_in_model"]
        .astype(str)
        .str.strip()
        .str.lower()
        .eq("yes")
    ][
        ["rfr_id", "component_category", "fault_family"]
    ].copy()

    mapping["rfr_id"] = mapping["rfr_id"].astype("int64")

    if mapping["rfr_id"].duplicated().any():
        raise ValueError(
            "Duplicate RFR identifiers found in candidate mapping."
        )

    if mapping["fault_family"].isna().any():
        raise ValueError(
            "Included labels contain missing fault-family assignments."
        )

    if mapping["component_category"].isna().any():
        raise ValueError(
            "Included labels contain missing component categories."
        )

    if len(mapping) != 188:
        raise ValueError(
            f"Expected 188 included labels, found {len(mapping)}."
        )

    # =========================================================
    # CONNECT TO DUCKDB
    # =========================================================

    con = duckdb.connect()

    con.register("fault_mapping", mapping)

    # =========================================================
    # CALCULATE FULL-YEAR FAULT FAMILY SUPPORT
    # =========================================================

    query = """
        SELECT
            m.component_category,
            m.fault_family,

            COUNT(DISTINCT d.test_id)
                AS distinct_tests,

            COUNT(DISTINCT d.vehicle_id)
                AS distinct_vehicles,

            COUNT(*)
                AS defect_records,

            COUNT(DISTINCT d.rfr_id)
                AS rfr_label_count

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
                WHEN 'Lighting' THEN 4
                WHEN 'Steering' THEN 5
                WHEN 'Visibility' THEN 6
                ELSE 7
            END,

            distinct_tests DESC
    """

    results = con.execute(
        query,
        [PARQUET_GLOB]
    ).fetchdf()

    # =========================================================
    # VALIDATE RESULTS
    # =========================================================

    expected_families = mapping[
        ["component_category", "fault_family"]
    ].drop_duplicates()

    actual_families = results[
        ["component_category", "fault_family"]
    ].drop_duplicates()

    missing_families = expected_families.merge(
        actual_families,
        on=["component_category", "fault_family"],
        how="left",
        indicator=True,
    )

    missing_families = missing_families[
        missing_families["_merge"] == "left_only"
    ]

    if not missing_families.empty:
        raise ValueError(
            "Some proposed fault families have no matching "
            "records in the 2024 dataset:\n"
            + missing_families.to_string(index=False)
        )

    if len(results) != 47:
        raise ValueError(
            f"Expected 47 fault families, found {len(results)}."
        )

    # =========================================================
    # SAVE RESULTS
    # =========================================================

    results.to_csv(OUTPUT_PATH, index=False)

    # =========================================================
    # DISPLAY SUMMARY
    # =========================================================

    print("\nSIX-COMPONENT FAULT FAMILY SUPPORT")
    print("=" * 90)

    print("\nFault families by component:")

    print(
        results.groupby("component_category")["fault_family"]
        .nunique()
        .reindex(COMPONENT_ORDER.keys())
        .to_string()
    )

    print("\nFull-year fault family support:")
    print(
        results.to_string(index=False)
    )

    print("\nSUMMARY")
    print("=" * 90)

    print("Included RFR labels:", len(mapping))
    print("Fault families:", len(results))
    print(
        "Total defect records:",
        f"{results['defect_records'].sum():,}"
    )

    print(
        "Lowest distinct test support:",
        f"{results['distinct_tests'].min():,}"
    )

    print(
        "Highest distinct test support:",
        f"{results['distinct_tests'].max():,}"
    )

    print(
        "\nSaved results to:",
        OUTPUT_PATH
    )

    con.close()


if __name__ == "__main__":
    main()
