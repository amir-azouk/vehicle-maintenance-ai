
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FAILURES_DIR = (
    PROJECT_ROOT
    / "data/raw/MOT Testing data failure item (2024)"
)

LOOKUP_PATH = (
    PROJECT_ROOT
    / "data/raw/MOT lookup tables/item_detail.csv"
)

MISSING_RFR_IDS = [
    "32135", "32134", "32141", "32139", "32140",
    "32138", "32133", "32142", "32136",
    "40105", "40098", "40323", "40652",
]


def main():
    print("Loading lookup table...")
    lookup = pd.read_csv(
        LOOKUP_PATH,
        sep="|",
        dtype="string"
    )

    print("\nChecking lookup coverage:")
    for rfr_id in MISSING_RFR_IDS:
        matches = lookup[lookup["rfr_id"] == rfr_id]

        print(
            f"RFR {rfr_id}: "
            f"{len(matches)} lookup records"
        )

    monthly_records = []

    for month in range(1, 13):
        month_str = f"{month:02d}"
        file_path = (
            FAILURES_DIR
            / f"test_item_2024{month_str}.csv"
        )

        print(f"\nProcessing {month_str}/2024...")

        failures = pd.read_csv(
            file_path,
            sep=",",
            dtype="string"
        )

        # Remove repeated header rows.
        failures = failures[
            failures["test_id"] != "test_id"
        ].copy()

        missing = failures[
            failures["rfr_id"].isin(MISSING_RFR_IDS)
        ].copy()

        missing["month"] = month_str
        monthly_records.append(missing)

        print(f"Matching records: {len(missing)}")

    all_missing = pd.concat(
        monthly_records,
        ignore_index=True
    )

    print("\nRecords by month and RFR ID:")
    monthly_summary = (
        all_missing
        .groupby(["month", "rfr_id", "rfr_type_code"])
        .size()
        .reset_index(name="records")
    )

    print(monthly_summary.to_string(index=False))

    print("\nTotal records by RFR ID:")
    rfr_summary = (
        all_missing
        .groupby("rfr_id")
        .size()
        .reset_index(name="records")
        .sort_values("records", ascending=False)
    )

    print(rfr_summary.to_string(index=False))

    output_path = (
        PROJECT_ROOT
        / "data/processed/missing_rfr_investigation_2024.csv"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    monthly_summary.to_csv(output_path, index=False)

    print(f"\nMonthly investigation saved to: {output_path}")


if __name__ == "__main__":
    main()
