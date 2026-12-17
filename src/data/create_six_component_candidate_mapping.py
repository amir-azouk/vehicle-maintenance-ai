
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


def main():
    existing = pd.read_csv(EXISTING_PATH)
    additional = pd.read_csv(ADDITIONAL_PATH)

    details = pd.read_csv(DETAIL_PATH)
    groups = pd.read_csv(GROUP_PATH, sep="|")

    # Retain the 105 existing mechanical candidate labels.
    existing = existing[
        existing["include_in_model"].astype(str).str.lower() == "yes"
    ].copy()

    existing["component_category"] = (
        existing["component_category"].astype(str).str.strip()
    )

    # Select additional labels meeting the provisional threshold.
    additional = additional[
        additional["distinct_tests"] >= MINIMUM_TEST_SUPPORT
    ].copy()

    additional["component_category"] = (
        additional["component_name"]
        .map(COMPONENT_NAMES)
    )

    if additional["component_category"].isna().any():
        raise ValueError("An additional component could not be mapped.")

    # Retrieve official inspection descriptions.
    details = details[
        details["test_class_id"] == 4
    ].copy()

    detail_lookup = details[
        ["rfr_id", "rfr_insp_manual_desc"]
    ].drop_duplicates()

    if detail_lookup["rfr_id"].duplicated().any():
        raise ValueError("Ambiguous RFR inspection descriptions found.")

    # Retrieve inspection item names.
    groups = groups[
        groups["test_class_id"] == 4
    ].copy()

    group_lookup = groups[
        ["test_item_id", "item_name"]
    ].drop_duplicates()

    if group_lookup["test_item_id"].duplicated().any():
        raise ValueError("Ambiguous inspection item mappings found.")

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

    # Construct additional candidate rows using the existing schema.
    new_labels = pd.DataFrame({
        "component_category": additional["component_category"],
        "fault_family": pd.NA,
        "rfr_id": additional["rfr_id"],
        "dvsa_defect_description": additional["dvsa_defect_description"],
        "dvsa_inspection_item": additional["item_name"],
        "rfr_insp_manual_desc": additional["rfr_insp_manual_desc"],
        "distinct_tests": additional["distinct_tests"],
        "mapping_status": "PENDING",
        "mapping_notes": (
            "Additional component candidate; "
            "fault-family assignment pending review."
        ),
        "include_in_model": "Yes",
    })

    # Combine the existing and additional candidates.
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
            + duplicates[["component_category", "rfr_id"]].to_string(
                index=False
            )
        )

    combined = combined.sort_values(
        ["component_category", "distinct_tests"],
        ascending=[True, False],
    ).reset_index(drop=True)

    combined.to_csv(OUTPUT_PATH, index=False)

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

    print("\nMissing inspection descriptions:")
    print(combined["rfr_insp_manual_desc"].isna().sum())

    print("\nMissing inspection item names:")
    print(combined["dvsa_inspection_item"].isna().sum())

    print("\nFault-family assignments still pending:")
    print(combined["fault_family"].isna().sum())

    print(f"\nSaved consolidated mapping to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
