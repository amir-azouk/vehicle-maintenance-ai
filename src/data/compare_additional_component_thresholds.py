
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    ROOT / "data/processed/additional_component_label_support_2024.csv"
)

OUTPUT_PATH = (
    ROOT / "data/processed/additional_component_threshold_comparison_2024.csv"
)

THRESHOLDS = [1_000, 5_000, 10_000, 20_000]


def main():
    df = pd.read_csv(INPUT_PATH)

    results = []

    for component, group in df.groupby("component_name"):

        total_labels = len(group)
        total_label_support = group["distinct_tests"].sum()

        for threshold in THRESHOLDS:

            eligible = group[
                group["distinct_tests"] >= threshold
            ]

            retained_labels = len(eligible)

            retained_label_support = eligible["distinct_tests"].sum()

            results.append({
                "component": component,
                "minimum_distinct_tests": threshold,
                "total_labels": total_labels,
                "retained_labels": retained_labels,
                "excluded_labels": total_labels - retained_labels,
                "percentage_labels_retained": (
                    retained_labels / total_labels * 100
                ),
                "retained_label_support": int(retained_label_support),
                "percentage_of_label_support_retained": (
                    retained_label_support / total_label_support * 100
                ),
            })

    results_df = pd.DataFrame(results)

    results_df.to_csv(OUTPUT_PATH, index=False)

    print("\nADDITIONAL COMPONENT THRESHOLD COMPARISON — 2024")
    print("=" * 100)

    for component, group in results_df.groupby("component"):

        print(f"\n{component}")
        print("-" * 80)

        print(
            group[
                [
                    "minimum_distinct_tests",
                    "retained_labels",
                    "excluded_labels",
                    "percentage_labels_retained",
                    "percentage_of_label_support_retained",
                ]
            ].to_string(index=False)
        )

    print(f"\nSaved results to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
