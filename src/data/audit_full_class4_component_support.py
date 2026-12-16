from pathlib import Path

import duckdb
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

DETAIL_PATH = ROOT / "data/raw/item_detail_latest.csv"
GROUP_PATH = ROOT / "data/raw/MOT lookup tables/item_group.csv"
CACHE_PATH = ROOT / "data/processed/monthly_cache/*.parquet"
OUTPUT_PATH = ROOT / "data/processed/full_class4_component_support_2024.csv"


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


def build_component_mapping():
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

    mapping = details[
        ["rfr_id", "component_name", "component_key"]
    ].drop_duplicates()

    # Each RFR must map to exactly one component.
    mappings_per_rfr = mapping.groupby("rfr_id")["component_key"].nunique()
    ambiguous = mappings_per_rfr[mappings_per_rfr > 1]

    if not ambiguous.empty:
        raise ValueError(
            f"{len(ambiguous)} RFR identifiers map to multiple components. "
            "Inspect the lookup mapping before continuing."
        )

    if (mapping["component_key"] == "unmapped").any():
        raise ValueError("Some Class 4 RFR identifiers remain unmapped.")

    mapping = mapping.drop_duplicates(subset=["rfr_id"])

    print("Class 4 RFR identifiers mapped:", mapping["rfr_id"].nunique())
    print("Unmapped identifiers:", 0)

    return mapping


def main():
    mapping = build_component_mapping()

    connection = duckdb.connect()
    connection.register("component_mapping", mapping)

    query = f"""
        SELECT
            m.component_name,
            COUNT(*) AS defect_records,
            COUNT(DISTINCT d.test_id) AS distinct_tests,
            COUNT(DISTINCT d.vehicle_id) AS distinct_vehicles,
            COUNT(DISTINCT d.rfr_id) AS rfr_identifiers
        FROM read_parquet('{CACHE_PATH.as_posix()}') AS d
        INNER JOIN component_mapping AS m
            ON d.rfr_id = m.rfr_id
        GROUP BY m.component_key, m.component_name
        ORDER BY defect_records DESC
    """

    results = connection.execute(query).df()
    connection.close()

    results.to_csv(OUTPUT_PATH, index=False)

    print("\nFULL CLASS 4 COMPONENT SUPPORT — 2024")
    print("=" * 100)
    print(results.to_string(index=False))

    print(f"\nSaved results to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
