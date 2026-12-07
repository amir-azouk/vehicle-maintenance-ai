
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FAILURES_DIR = (
    PROJECT_ROOT
    / "data/raw/MOT Testing data failure item (2024)"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "data/raw/MOT testing data results (2024)"
)

LOOKUP_PATH = (
    PROJECT_ROOT
    / "data/raw/MOT lookup tables/item_detail.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data/processed/missing_rfr_vehicle_classes_2024.csv"
)

MISSING_RFR_IDS = [
    "32135", "32134", "32141", "32139", "32140",
    "32138", "32133", "32142", "32136",
    "40105", "40098", "40323", "40652",
]


def main():
    print("Loading lookup table...", flush=True)

    lookup = pd.read_csv(
        LOOKUP_PATH,
        sep="|",
        dtype="string",
        usecols=["rfr_id", "test_class_id"]
    )

    print("\nExisting lookup definitions:", flush=True)

    for rfr_id in MISSING_RFR_IDS:
        matches = lookup[lookup["rfr_id"] == rfr_id]

        if not matches.empty:
            classes = sorted(
                matches["test_class_id"].dropna().unique()
            )
            print(f"RFR {rfr_id}: Classes {classes}", flush=True)
        else:
            print(f"RFR {rfr_id}: No lookup definitions", flush=True)

    monthly_summaries = []

    for month in range(1, 13):
        month_str = f"{month:02d}"

        failures_path = (
            FAILURES_DIR / f"test_item_2024{month_str}.csv"
        )

        results_path = (
            RESULTS_DIR / f"test_result_2024{month_str}.csv"
        )

        print(
            f"\nProcessing {month_str}/2024...",
            flush=True
        )

        # Load only the two columns needed to map test IDs to classes.
        results = pd.read_csv(
            results_path,
            sep=",",
            escapechar="\\",
            dtype="string",
            usecols=["test_id", "test_class_id"]
        )

        results = results[
            results["test_id"] != "test_id"
        ].dropna(subset=["test_id"]).copy()

        class_mapping = results.drop_duplicates()

        # Identify test IDs associated with more than one class.
        class_counts = (
            class_mapping.groupby("test_id")["test_class_id"]
            .nunique(dropna=False)
        )

        ambiguous_ids = class_counts[
            class_counts > 1
        ].index

        print(
            f"Ambiguous test IDs: {len(ambiguous_ids):,}",
            flush=True
        )

        class_mapping = class_mapping[
            ~class_mapping["test_id"].isin(ambiguous_ids)
        ].drop_duplicates(subset="test_id")

        print(
            "Reading failure records in chunks...",
            flush=True
        )

        monthly_counts = {}

        chunks = pd.read_csv(
            failures_path,
            sep=",",
            dtype="string",
            usecols=[
                "test_id",
                "rfr_id",
                "rfr_type_code"
            ],
            chunksize=500_000
        )

        for chunk_number, chunk in enumerate(chunks, start=1):

            # Remove repeated headers.
            chunk = chunk[
                chunk["test_id"] != "test_id"
            ]

            # Filter before performing the merge.
            chunk = chunk[
                chunk["rfr_id"].isin(MISSING_RFR_IDS)
            ].copy()

            if chunk.empty:
                continue

            chunk = chunk.merge(
                class_mapping,
                on="test_id",
                how="left",
                validate="many_to_one"
            )

            counts = (
                chunk.groupby(
                    ["rfr_id", "test_class_id", "rfr_type_code"],
                    dropna=False
                )
                .size()
            )

            for key, count in counts.items():
                monthly_counts[key] = (
                    monthly_counts.get(key, 0) + count
                )

            print(
                f"  Processed chunk {chunk_number:,}",
                flush=True
            )

        for (rfr_id, vehicle_class, item_type), count in monthly_counts.items():
            monthly_summaries.append({
                "month": month_str,
                "rfr_id": rfr_id,
                "test_class_id": vehicle_class,
                "rfr_type_code": item_type,
                "records": count
            })

        print(
            f"Finished {month_str}/2024. "
            f"Matching records: {sum(monthly_counts.values()):,}",
            flush=True
        )

    summary = pd.DataFrame(monthly_summaries)

    if summary.empty:
        print("\nNo matching records found.", flush=True)
        return

    summary = summary.sort_values(
        ["rfr_id", "test_class_id", "month"]
    )

    print("\nRecords by RFR ID and vehicle class:", flush=True)

    class_summary = (
        summary.groupby(
            ["rfr_id", "test_class_id"],
            dropna=False
        )["records"]
        .sum()
        .reset_index()
        .sort_values(
            ["rfr_id", "records"],
            ascending=[True, False]
        )
    )

    print(class_summary.to_string(index=False), flush=True)
    
    print("\nDecember RFR breakdown:", flush=True)

    december_summary = summary[
        (summary["month"] == "12")
        & (summary["rfr_id"].isin([
            "32133", "32134", "32135", "32136",
            "32138", "32139", "32140", "32141", "32142"
        ]))
    ]

    print(
        december_summary.to_string(index=False),
        flush=True
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    summary.to_csv(OUTPUT_PATH, index=False)

    print(
        f"\nInvestigation saved to: {OUTPUT_PATH}",
        flush=True
    )


if __name__ == "__main__":
    main()
