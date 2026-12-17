from pathlib import Path

import duckdb
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

DETAIL_PATH = ROOT / "data/raw/item_detail_latest.csv"
GROUP_PATH = ROOT / "data/raw/MOT lookup tables/item_group.csv"
CACHE_PATH = ROOT / "data/processed/monthly_cache/*.parquet"
OUTPUT_PATH = ROOT / "data/processed/additional_component_label_support_2024.csv"

TARGET_COMPONENTS = {
    "lamps, reflectors and electrical equipment",
    "steering",
    "visibility",
}

SECTION_NAMES = {
    20158: "Lamps, reflectors and electrical equipment",
    20106: "Steering",
    20147: "Visibility",
}

SECTION_NAMES = {
    20003: "Brakes",
    20106: "Steering",
    20147: "Visibility",
    20158: "Lamps, Reflectors and Electrical Equipment",
    20218: "Suspension",
    20310: "Body, chassis, structure",
    20365: "Speedometer and speed limiter",
    20366: "Seat Belts and Supplementary Restraint Systems",
    20385: "Noise, emissions and leaks",
    20422: "Buses and coaches supplementary tests",
    20431: "Seat belt installation check",
    20448: "Road Wheels",
    20449: "Tyres",
}


def build_mapping():
    details = pd.read_csv(DETAIL_PATH)
    groups = pd.read_csv(GROUP_PATH, sep="|")

    details = details[details["test_class_id"] == 4].copy()
    groups = groups[groups["test_class_id"] == 4].copy()

    group_lookup = groups.set_index("test_item_id").to_dict("index")

    def find_component(row):
        current = row["test_item_id"]
        visited = set()

        while pd.notna(current):
            current = int(current)

            if current in visited or current not in group_lookup:
                break

            visited.add(current)
            item = group_lookup[current]
            parent = item["parent_id"]

            if pd.isna(parent) or int(parent) == 0:
                section_id = row["test_item_set_section_id"]
                if pd.notna(section_id) and int(section_id) in {
                    20158, 20106, 20147
                }:
                    return SECTION_NAMES[int(section_id)]

                return item["item_name"]

            current = parent

        section_id = row["test_item_set_section_id"]
        if pd.notna(section_id):
            return SECTION_NAMES.get(int(section_id), "UNMAPPED")

        return "UNMAPPED"

    details["component_name"] = details.apply(find_component, axis=1)
    details["component_key"] = (
        details["component_name"].str.strip().str.lower()
    )

    details = details[
        details["component_key"].isin(TARGET_COMPONENTS)
    ].copy()

    mapping = details[
        [
            "rfr_id",
            "rfr_desc",
            "test_item_id",
            "component_name",
            "component_key",
        ]
    ].drop_duplicates()

    ambiguous = mapping.groupby("rfr_id").agg(
        descriptions=("rfr_desc", "nunique"),
        components=("component_key", "nunique"),
    )

    ambiguous = ambiguous[
        (ambiguous["descriptions"] > 1)
        | (ambiguous["components"] > 1)
    ]

    if not ambiguous.empty:
        raise ValueError(
            f"{len(ambiguous)} RFR identifiers have ambiguous mappings."
        )

    mapping = mapping.drop_duplicates(subset=["rfr_id"])

    print("Selected components:")
    print(mapping.groupby("component_name")["rfr_id"].nunique().to_string())
    print("\nTotal selected RFR identifiers:", mapping["rfr_id"].nunique())

    return mapping


def main():
    mapping = build_mapping()

    connection = duckdb.connect()
    connection.register("label_mapping", mapping)

    query = f"""
        SELECT
            m.component_name,
            d.rfr_id,
            m.rfr_desc AS dvsa_defect_description,
            m.test_item_id,
            COUNT(*) AS defect_records,
            COUNT(DISTINCT d.test_id) AS distinct_tests,
            COUNT(DISTINCT d.vehicle_id) AS distinct_vehicles
        FROM read_parquet('{CACHE_PATH.as_posix()}') AS d
        INNER JOIN label_mapping AS m
            ON d.rfr_id = m.rfr_id
        GROUP BY
            m.component_name,
            d.rfr_id,
            m.rfr_desc,
            m.test_item_id
        ORDER BY
            m.component_name,
            distinct_tests DESC
    """

    results = connection.execute(query).df()
    connection.close()

    component_totals = (
        results.groupby("component_name")["distinct_tests"]
        .sum()
        .to_dict()
    )

    results["component_test_count_sum"] = (
        results["component_name"].map(component_totals)
    )

    results["percentage_of_component_test_count_sum"] = (
        results["distinct_tests"]
        / results["component_test_count_sum"]
        * 100
    )

    results.to_csv(OUTPUT_PATH, index=False)

    print("\nADDITIONAL COMPONENT LABEL SUPPORT — 2024")
    print("=" * 100)

    for component, group in results.groupby("component_name"):
        print(f"\n{component}")
        print("-" * 80)
        print("RFR labels:", len(group))
        print("Lowest distinct test support:", group["distinct_tests"].min())
        print("Median distinct test support:", int(group["distinct_tests"].median()))
        print("Highest distinct test support:", group["distinct_tests"].max())
        print("Total defect records:", int(group["defect_records"].sum()))

        print("\nLabels by distinct test support:")
        print(
            group[
                [
                    "rfr_id",
                    "dvsa_defect_description",
                    "distinct_tests",
                    "distinct_vehicles",
                ]
            ].to_string(index=False)
        )

    print(f"\nSaved results to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
