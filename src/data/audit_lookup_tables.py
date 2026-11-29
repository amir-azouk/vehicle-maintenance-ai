
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

LOOKUP_FOLDER = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "MOT lookup tables"
)

def load_lookup(filename):
    return pd.read_csv(
        LOOKUP_FOLDER / filename,
        sep="|"
    )


# Load defect lookup tables
details = load_lookup("item_detail.csv")
groups = load_lookup("item_group.csv")

print("\n========== ITEM DETAIL AUDIT ==========")

print("Total records:", len(details))

print(
    "Unique defect IDs:",
    details["rfr_id"].nunique()
)

print(
    "Unique vehicle classes:",
    details["test_class_id"].nunique()
)

print("\nDeficiency categories:")
print(details["rfr_deficiency_category"].value_counts(dropna=False))

print("\nMissing values:")
print(details.isnull().sum())

print("\nDuplicate defect/class combinations:")
print(
    details.duplicated(
        subset=["rfr_id", "test_class_id"]
    ).sum()
)


print("\n========== ITEM GROUP AUDIT ==========")

print("Total records:", len(groups))

print(
    "Unique vehicle-system groups:",
    groups["item_name"].nunique()
)

print("\nMissing values:")
print(groups.isnull().sum())

print("\nExample vehicle-system categories:")
print(groups["item_name"].value_counts().head(20))
