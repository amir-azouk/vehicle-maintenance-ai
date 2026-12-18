
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

EXISTING_PATH = (
    ROOT / "data/processed/candidate_fault_label_mapping_proposed.csv"
)

ADDITIONAL_PATH = (
    ROOT / "data/processed/additional_component_label_support_2024.csv"
)

DETAIL_PATH = ROOT / "data/raw/item_detail_latest.csv"
GROUP_PATH = ROOT / "data/raw/MOT lookup tables/item_group.csv"

OUTPUT_PATH = (
    ROOT / "data/processed/six_component_candidate_mapping.csv"
)

MINIMUM_TEST_SUPPORT = 10_000

COMPONENT_NAMES = {
    "Lamps, Reflectors and Electrical Equipment": "Lighting",
    "Steering": "Steering",
    "Visibility": "Visibility",
}


# Proposed fault-family assignments for the 83 additional
# mechanical labels, using their official DVSA RFR identifiers.

ADDITIONAL_FAULT_FAMILIES = {

    # =========================================================
    # LIGHTING
    # =========================================================

    # Headlamp operation, condition and compatibility
    30865: "Headlamp operation, condition and compatibility",
    30867: "Headlamp operation, condition and compatibility",
    30878: "Headlamp operation, condition and compatibility",
    30866: "Headlamp operation, condition and compatibility",
    30873: "Headlamp operation, condition and compatibility",
    30870: "Headlamp operation, condition and compatibility",
    30880: "Headlamp operation, condition and compatibility",
    30877: "Headlamp operation, condition and compatibility",
    32109: "Headlamp operation, condition and compatibility",

    # Headlamp aim and alignment
    32017: "Headlamp aim and alignment",
    30898: "Headlamp aim and alignment",
    30895: "Headlamp aim and alignment",
    30894: "Headlamp aim and alignment",

    # Headlamp cleaning and levelling systems
    30891: "Headlamp cleaning and levelling systems",
    30888: "Headlamp cleaning and levelling systems",

    # Direction indicators and side repeaters
    30987: "Direction indicators and side repeaters",
    31002: "Direction indicators and side repeaters",
    30994: "Direction indicators and side repeaters",
    30996: "Direction indicators and side repeaters",
    32035: "Direction indicators and side repeaters",
    31009: "Direction indicators and side repeaters",
    31011: "Direction indicators and side repeaters",
    31016: "Direction indicators and side repeaters",
    31007: "Direction indicators and side repeaters",

    # Position lamps
    32041: "Position lamps",
    32040: "Position lamps",
    32033: "Position lamps",
    30914: "Position lamps",
    32042: "Position lamps",
    30916: "Position lamps",

    # Stop lamps
    30968: "Stop lamps",
    30969: "Stop lamps",
    30966: "Stop lamps",
    30971: "Stop lamps",
    30972: "Stop lamps",
    32022: "Stop lamps",

    # Registration plate lamps
    31084: "Registration plate lamps",
    31086: "Registration plate lamps",
    31090: "Registration plate lamps",
    31085: "Registration plate lamps",
    31088: "Registration plate lamps",

    # Rear fog lamps
    31043: "Rear fog lamps",
    31045: "Rear fog lamps",
    31049: "Rear fog lamps",

    # Rear reflectors
    31091: "Rear reflectors",
    31098: "Rear reflectors",

    # Reversing lamps
    32008: "Reversing lamps",

    # Battery security and electrical safety
    31130: "Battery security and electrical safety",
    31132: "Battery security and electrical safety",
    31131: "Battery security and electrical safety",

    # Horns and warning devices
    32124: "Horns and warning devices",

    # Lighting switches and controls
    31040: "Lighting switches and controls",

    # =========================================================
    # STEERING
    # =========================================================

    # Steering ball joints and track rod ends
    30599: "Steering ball joints and track rod ends",
    30607: "Steering ball joints and track rod ends",
    30616: "Steering ball joints and track rod ends",
    30621: "Steering ball joints and track rod ends",
    30622: "Steering ball joints and track rod ends",
    30623: "Steering ball joints and track rod ends",
    30617: "Steering ball joints and track rod ends",

    # Steering rack and gaiters
    30776: "Steering rack and gaiters",
    30590: "Steering rack and gaiters",
    30589: "Steering rack and gaiters",

    # Steering operation and fluid condition
    30694: "Steering operation and fluid condition",
    30544: "Steering operation and fluid condition",

    # Steering pipes and hydraulic hoses
    30698: "Steering pipes and hydraulic hoses",
    30701: "Steering pipes and hydraulic hoses",

    # Steering column bearings
    30750: "Steering column bearings",

    # Steering universal joints
    32067: "Steering universal joints",

    # Power steering operation and fluid systems
    30721: "Steering operation and fluid condition",

    # =========================================================
    # VISIBILITY
    # =========================================================

    # Mirrors and rear visibility
    30842: "Mirrors and rear visibility",
    30843: "Mirrors and rear visibility",
    30845: "Mirrors and rear visibility",

    # Driver visibility and obstructions
    32094: "Driver visibility and obstructions",
    32095: "Driver visibility and obstructions",

    # Windscreen condition
    30823: "Windscreen condition",
    30826: "Windscreen condition",

    # Windscreen wipers
    30858: "Windscreen wipers",
    30856: "Windscreen wipers",
    30855: "Windscreen wipers",

    # Windscreen washers
    30861: "Windscreen washers",
    30860: "Windscreen washers",
    30859: "Windscreen washers",

    # Bonnet securing and retention
    30818: "Bonnet securing and retention",
}


# Inspection categories that should be retained for traceability
# but excluded from mechanical fault model training.

EXCLUDED_RFR_IDS = {
    32130: (
        "Unable to test headlamp aim; "
        "not a mechanical fault."
    ),
}


def main():

    # =========================================================
    # LOAD SOURCE DATA
    # =========================================================

    existing = pd.read_csv(EXISTING_PATH)
    additional = pd.read_csv(ADDITIONAL_PATH)

    details = pd.read_csv(DETAIL_PATH)
    groups = pd.read_csv(GROUP_PATH, sep="|")

    # =========================================================
    # RETAIN EXISTING 105 MECHANICAL LABELS
    # =========================================================

    existing = existing[
        existing["include_in_model"]
        .astype(str)
        .str.lower()
        .eq("yes")
    ].copy()

    existing["component_category"] = (
        existing["component_category"]
        .astype(str)
        .str.strip()
    )

    # =========================================================
    # SELECT ADDITIONAL LABELS
    # =========================================================

    additional = additional[
        additional["distinct_tests"] >= MINIMUM_TEST_SUPPORT
    ].copy()

    additional["component_category"] = (
        additional["component_name"]
        .map(COMPONENT_NAMES)
    )

    if additional["component_category"].isna().any():
        raise ValueError(
            "An additional component could not be mapped."
        )

    # =========================================================
    # RETRIEVE OFFICIAL INSPECTION DESCRIPTIONS
    # =========================================================

    details = details[
        details["test_class_id"] == 4
    ].copy()

    detail_lookup = details[
        ["rfr_id", "rfr_insp_manual_desc"]
    ].drop_duplicates()

    if detail_lookup["rfr_id"].duplicated().any():
        raise ValueError(
            "Ambiguous RFR inspection descriptions found."
        )

    # =========================================================
    # RETRIEVE INSPECTION ITEM NAMES
    # =========================================================

    groups = groups[
        groups["test_class_id"] == 4
    ].copy()

    group_lookup = groups[
        ["test_item_id", "item_name"]
    ].drop_duplicates()

    if group_lookup["test_item_id"].duplicated().any():
        raise ValueError(
            "Ambiguous inspection item mappings found."
        )

    additional = additional.merge(
        detail_lookup,
        on="rfr_id",
        how="left",
        validate="one_to_one",
    )

    additional = additional.merge(
        group_lookup,
        on="test_item_id",
        how="left",
        validate="many_to_one",
    )

    # =========================================================
    # ASSIGN ADDITIONAL FAULT FAMILIES
    # =========================================================

    additional["fault_family"] = (
        additional["rfr_id"]
        .map(ADDITIONAL_FAULT_FAMILIES)
    )

    additional["include_in_model"] = "Yes"

    additional["mapping_status"] = "MAPPED"

    additional["mapping_notes"] = (
        "Assigned to a proposed fault family using "
        "the DVSA RFR identifier."
    )

    # Exclude non-mechanical inspection categories.
    excluded_mask = additional["rfr_id"].isin(
        EXCLUDED_RFR_IDS
    )

    additional.loc[
        excluded_mask, "fault_family"
    ] = pd.NA

    additional.loc[
        excluded_mask, "include_in_model"
    ] = "No"

    additional.loc[
        excluded_mask, "mapping_status"
    ] = "EXCLUDED"

    additional.loc[
        excluded_mask, "mapping_notes"
    ] = (
        additional.loc[
            excluded_mask, "rfr_id"
        ].map(EXCLUDED_RFR_IDS)
    )

    # Check that every included additional label has a family.
    unmapped = additional[
        additional["fault_family"].isna()
        & (additional["include_in_model"] == "Yes")
    ]

    if not unmapped.empty:
        raise ValueError(
            "Additional mechanical labels have no family assignment:\n"
            + unmapped[
                ["rfr_id", "dvsa_defect_description"]
            ].to_string(index=False)
        )

    # Check that all expected additional labels were accounted for.
    expected_additional_ids = (
        set(ADDITIONAL_FAULT_FAMILIES)
        | set(EXCLUDED_RFR_IDS)
    )

    actual_additional_ids = set(
        additional["rfr_id"].astype(int)
    )

    if expected_additional_ids != actual_additional_ids:
        missing = (
            expected_additional_ids - actual_additional_ids
        )

        unexpected = (
            actual_additional_ids - expected_additional_ids
        )

        raise ValueError(
            "Additional RFR mapping does not match the selected dataset.\n"
            f"Missing RFR IDs: {sorted(missing)}\n"
            f"Unexpected RFR IDs: {sorted(unexpected)}"
        )

    # =========================================================
    # CONSTRUCT ADDITIONAL CANDIDATE ROWS
    # =========================================================

    new_labels = pd.DataFrame({
        "component_category": additional["component_category"],
        "fault_family": additional["fault_family"],
        "rfr_id": additional["rfr_id"],
        "dvsa_defect_description": (
            additional["dvsa_defect_description"]
        ),
        "dvsa_inspection_item": additional["item_name"],
        "rfr_insp_manual_desc": (
            additional["rfr_insp_manual_desc"]
        ),
        "distinct_tests": additional["distinct_tests"],
        "mapping_status": additional["mapping_status"],
        "mapping_notes": additional["mapping_notes"],
        "include_in_model": additional["include_in_model"],
    })

    # =========================================================
    # COMBINE EXISTING AND ADDITIONAL CANDIDATES
    # =========================================================

    combined = pd.concat(
        [existing, new_labels],
        ignore_index=True,
    )

    # Preserve one row per RFR identifier.
    if combined["rfr_id"].duplicated().any():

        duplicates = combined[
            combined["rfr_id"].duplicated(keep=False)
        ]

        raise ValueError(
            "Duplicate RFR identifiers found:\n"
            + duplicates[
                ["component_category", "rfr_id"]
            ].to_string(index=False)
        )

    combined = combined.sort_values(
        ["component_category", "distinct_tests"],
        ascending=[True, False],
    ).reset_index(drop=True)

    # =========================================================
    # VALIDATE FINAL DATASET
    # =========================================================

    included = combined[
        combined["include_in_model"]
        .astype(str)
        .str.lower()
        .eq("yes")
    ]

    excluded = combined[
        combined["include_in_model"]
        .astype(str)
        .str.lower()
        .eq("no")
    ]

    pending = included[
        included["fault_family"].isna()
    ]

    if len(combined) != 189:
        raise ValueError(
            f"Expected 189 total labels, found {len(combined)}."
        )

    if len(included) != 188:
        raise ValueError(
            f"Expected 188 included labels, found {len(included)}."
        )

    if len(excluded) != 1:
        raise ValueError(
            f"Expected 1 excluded label, found {len(excluded)}."
        )

    if not pending.empty:
        raise ValueError(
            "Some included labels still have no fault-family assignment:\n"
            + pending[["rfr_id", "component_category"]].to_string(
                index=False
            )
        )

    # =========================================================
    # SAVE CONSOLIDATED MAPPING
    # =========================================================

    combined.to_csv(OUTPUT_PATH, index=False)

    # =========================================================
    # PRINT SUMMARY
    # =========================================================

    print("\nSIX-COMPONENT CANDIDATE DATASET")
    print("=" * 80)

    print("\nLabels by component:")
    print(
        combined.groupby("component_category")["rfr_id"]
        .nunique()
        .to_string()
    )

    print("\nTotal candidate labels:", len(combined))

    print(
        "Existing mechanical labels:",
        len(existing),
    )

    print(
        "Additional component labels:",
        len(new_labels),
    )

    print(
        "\nMechanical labels included in modelling:",
        len(included),
    )

    print("Excluded labels:", len(excluded))

    print(
        "\nIncluded labels pending family assignment:",
        len(pending),
    )

    print("\nAdditional fault families:")
    print(
        new_labels[
            new_labels["include_in_model"] == "Yes"
        ].groupby(
            ["component_category", "fault_family"]
        )["rfr_id"]
        .nunique()
        .to_string()
    )

    print("\nExcluded RFR identifiers:")
    print(
        excluded[
            ["rfr_id", "dvsa_defect_description", "mapping_notes"]
        ].to_string(index=False)
    )

    print(f"\nSaved consolidated mapping to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
