
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "data/processed/individual_fault_label_support_2024.csv"
)

df = pd.read_csv(INPUT_PATH)

families_to_review = [
    "Brake pads and linings",
    "Rigid brake pipes",
    "Tread depth and wear",
    "Tyre separation, bulges and lumps",
    "Suspension arms, linkages and anti-roll bars",
]

review = df[df["fault_family"].isin(families_to_review)].copy()

review = review.sort_values(
    ["fault_family", "distinct_tests"],
    ascending=[True, False],
)

columns = [
    "component_category",
    "fault_family",
    "rfr_id",
    "dvsa_defect_description",
    "dvsa_inspection_item",
    "distinct_tests",
    "distinct_vehicles",
    "percentage_of_family_tests",
]

print("\nIMBALANCED FAULT FAMILY REVIEW\n")
print(review[columns].to_string(index=False))
