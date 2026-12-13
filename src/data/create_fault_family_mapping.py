import pandas as pd
from pathlib import Path

INPUT = Path("data/processed/candidate_fault_label_mapping.csv")
OUTPUT = Path("data/processed/candidate_fault_label_mapping_proposed.csv")

# Each RFR ID is assigned to one proposed fault family.
families = {
    "Brakes": {
        "Brake pads and linings": [
            30329, 32032, 30324
        ],
        "Brake discs and drums": [
            30335, 30333
        ],
        "Rigid brake pipes": [
            30305, 30304, 30307, 30306
        ],
        "Flexible brake hoses": [
            32013, 32018, 30312, 30316
        ],
        "Brake fluid, reservoirs and hydraulic components": [
            30290, 30286, 30388
        ],
        "Service brake performance and imbalance": [
            30478, 32066, 30477, 30479, 30002,
            30004, 30480, 30006, 30475, 30476,
            30473, 30474, 30494
        ],
        "Parking brake performance and mechanisms": [
            30012, 30013, 30016, 30499, 30507,
            30516, 30500, 30255, 30256, 30353
        ],
        "Brake pedals, controls and electronic systems": [
            30217, 30216, 30220, 30212, 30536, 31837
        ],
    },
    "Suspension": {
        "Suspension pins and bushes": [
            31322, 31380, 31292, 31424, 31452,
            31351, 31398, 31146, 31324
        ],
        "Ball joints": [
            31321, 31397, 31379, 31451, 31323
        ],
        "Ball joint dust covers": [
            31325, 31403, 31401, 31327,
            31383, 31385, 31455, 31457
        ],
        "Wheel bearings": [
            31156, 31158
        ],
        "Shock absorbers and damping": [
            32115, 32019, 32108, 31268
        ],
        "Springs and spring mountings": [
            31226, 31227, 31228, 31235
        ],
        "Suspension arms, linkages and anti-roll bars": [
            31302, 31361, 31394, 31391, 31386
        ],
        "Suspension structures, struts and mountings": [
            31407, 31485, 31501, 31434, 31274,
            31493, 31486, 31488, 31285, 32059
        ],
    },
    "Tyres": {
        "Tread depth and wear": [
            31194, 31195
        ],
        "Tyre cuts and structural damage": [
            31186, 31189, 31188
        ],
        "Tyre separation, bulges and lumps": [
            32037, 32036, 32020
        ],
        "Inflation and pressure monitoring": [
            32055, 32056
        ],
        "Tyre fitment, size and valves": [
            31181, 32007, 32016
        ],
    },
}

# Flatten the proposed assignments.
assignments = {}
for component, component_families in families.items():
    for family, rfr_ids in component_families.items():
        for rfr_id in rfr_ids:
            if rfr_id in assignments:
                raise ValueError(f"Duplicate RFR assignment: {rfr_id}")
            assignments[rfr_id] = {
                "fault_family": family,
                "include_in_model": "Yes",
                "mapping_notes": "",
            }

# This is a testing-status record, not a mechanical fault.
assignments[32129] = {
    "fault_family": "Not a mechanical fault - unable to test",
    "include_in_model": "No",
    "mapping_notes": "Exclude from mechanical fault classification; retain separately as a testing-status record.",
}

df = pd.read_csv(INPUT)
df["rfr_id"] = df["rfr_id"].astype(int)

candidate_ids = set(df["rfr_id"])
assigned_ids = set(assignments)

missing = candidate_ids - assigned_ids
unexpected = assigned_ids - candidate_ids

if missing or unexpected:
    raise ValueError(
        f"Mapping mismatch. Missing IDs: {sorted(missing)}; "
        f"Unexpected IDs: {sorted(unexpected)}"
    )

df["fault_family"] = df["rfr_id"].map(
    lambda x: assignments[x]["fault_family"]
)
df["include_in_model"] = df["rfr_id"].map(
    lambda x: assignments[x]["include_in_model"]
)
df["mapping_notes"] = df["rfr_id"].map(
    lambda x: assignments[x]["mapping_notes"]
)
df["mapping_status"] = "PROPOSED"

df.to_csv(OUTPUT, index=False)

print("Created:", OUTPUT)
print("Total candidate labels:", len(df))
print("Assigned fault families:", df["fault_family"].nunique())
print("Included in mechanical fault model:",
      (df["include_in_model"] == "Yes").sum())
print("Excluded from mechanical fault model:",
      (df["include_in_model"] == "No").sum())
print("\nLabels per component:")
print(df.groupby("component_category")["rfr_id"].count())
print("\nLabels per proposed family:")
print(df.groupby(
    ["component_category", "fault_family"]
).size().to_string())
