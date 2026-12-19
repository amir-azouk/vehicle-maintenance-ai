
from pathlib import Path
import json

import duckdb
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "modeling"
RESULTS_DIR = DATA_DIR / "results" / "cross_validation"

TRAIN_PATH = DATA_DIR / "fault_classification_train.parquet"


def load_data():
    con = duckdb.connect()

    data = con.execute(
        """
        SELECT DISTINCT
            rfr_desc,
            component_category,
            fault_family
        FROM read_parquet(?)
        WHERE rfr_desc IS NOT NULL
          AND component_category IS NOT NULL
          AND fault_family IS NOT NULL
        """,
        [str(TRAIN_PATH)],
    ).df()

    con.close()

    if data["rfr_desc"].duplicated().any():
        raise ValueError(
            "A description maps to multiple records."
        )

    return data


def create_text_model():
    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                ngram_range=(1, 2),
                sublinear_tf=True,
                min_df=1,
            ),
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=42,
            ),
        ),
    ])


def create_component_model():
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "text",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=1,
                ),
                "rfr_desc",
            ),
            (
                "component",
                OneHotEncoder(handle_unknown="ignore"),
                ["component_category"],
            ),
        ]
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        (
            "classifier",
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=42,
            ),
        ),
    ])


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    data = load_data()

    family_counts = data["fault_family"].value_counts()

    eligible_families = family_counts[
        family_counts >= 2
    ].index

    eligible = data[
        data["fault_family"].isin(eligible_families)
    ].reset_index(drop=True)

    print("\nCROSS-VALIDATION DATA")
    print("=" * 65)
    print(f"Eligible descriptions: {len(eligible)}")
    print(f"Eligible families: {eligible['fault_family'].nunique()}")
    print(
        "Excluded single-description families:",
        len(family_counts[family_counts == 1]),
    )

    text_predictions = []
    component_predictions = []

    for index, row in eligible.iterrows():
        train = eligible.drop(index)
        test = eligible.loc[[index]]

        X_train_text = train["rfr_desc"]
        X_test_text = test["rfr_desc"]

        y_train = train["fault_family"]
        y_test = test["fault_family"].iloc[0]

        # Text-only experiment
        text_model = create_text_model()
        text_model.fit(X_train_text, y_train)

        text_prediction = text_model.predict(
            X_test_text
        )[0]

        text_predictions.append({
            "description": row["rfr_desc"],
            "component_category": row["component_category"],
            "actual_fault_family": y_test,
            "predicted_fault_family": text_prediction,
            "correct": text_prediction == y_test,
        })

        # Component-aware experiment
        X_train_component = train[
            ["rfr_desc", "component_category"]
        ]

        X_test_component = test[
            ["rfr_desc", "component_category"]
        ]

        component_model = create_component_model()

        component_model.fit(
            X_train_component,
            y_train,
        )

        component_prediction = component_model.predict(
            X_test_component
        )[0]

        component_predictions.append({
            "description": row["rfr_desc"],
            "component_category": row["component_category"],
            "actual_fault_family": y_test,
            "predicted_fault_family": component_prediction,
            "correct": component_prediction == y_test,
        })

        if (index + 1) % 10 == 0:
            print(
                f"Processed {index + 1}/{len(eligible)} descriptions"
            )

    text_df = pd.DataFrame(text_predictions)
    component_df = pd.DataFrame(component_predictions)

    labels = sorted(eligible["fault_family"].unique())

    def calculate_metrics(name, predictions):
        actual = predictions["actual_fault_family"]
        predicted = predictions["predicted_fault_family"]

        return {
            "experiment": name,
            "accuracy": float(
                accuracy_score(actual, predicted)
            ),
            "macro_precision": float(
                precision_score(
                    actual, predicted,
                    labels=labels,
                    average="macro",
                    zero_division=0,
                )
            ),
            "macro_recall": float(
                recall_score(
                    actual, predicted,
                    labels=labels,
                    average="macro",
                    zero_division=0,
                )
            ),
            "macro_f1": float(
                f1_score(
                    actual, predicted,
                    labels=labels,
                    average="macro",
                    zero_division=0,
                )
            ),
            "descriptions_evaluated": len(predictions),
            "fault_families": len(labels),
        }

    results = [
        calculate_metrics("Text only", text_df),
        calculate_metrics("Component-aware", component_df),
    ]

    results_df = pd.DataFrame(results)

    print("\nCROSS-VALIDATION RESULTS")
    print("=" * 65)
    print(results_df.to_string(index=False))

    text_df.to_csv(
        RESULTS_DIR / "text_only_predictions.csv",
        index=False,
    )

    component_df.to_csv(
        RESULTS_DIR / "component_aware_predictions.csv",
        index=False,
    )

    results_df.to_csv(
        RESULTS_DIR / "comparison.csv",
        index=False,
    )

    with open(
        RESULTS_DIR / "metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(results, file, indent=4)

    print("\nRESULTS SAVED")
    print("=" * 65)
    print(RESULTS_DIR)

    print("\nCross-validation completed successfully.")


if __name__ == "__main__":
    main()
