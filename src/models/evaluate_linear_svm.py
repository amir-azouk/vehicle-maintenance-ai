
from pathlib import Path
import json

import duckdb
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "modeling"
RESULTS_DIR = DATA_DIR / "results" / "linear_svm"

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

    counts = data["fault_family"].value_counts()

    eligible_families = counts[counts >= 2].index

    data = data[
        data["fault_family"].isin(eligible_families)
    ].reset_index(drop=True)

    return data


def create_model(classifier, component_aware):
    text_vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=1,
    )

    if component_aware:
        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "text",
                    text_vectorizer,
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
            ("classifier", classifier),
        ])

    return Pipeline([
        ("tfidf", text_vectorizer),
        ("classifier", classifier),
    ])


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    data = load_data()

    print("\nEVALUATION DATA")
    print("=" * 65)
    print(f"Descriptions: {len(data)}")
    print(f"Fault families: {data['fault_family'].nunique()}")

    configurations = [
        ("Logistic Regression - Text only", "lr", False),
        ("Logistic Regression - Component-aware", "lr", True),
        ("LinearSVC - Text only", "svm", False),
        ("LinearSVC - Component-aware", "svm", True),
    ]

    all_results = []
    prediction_outputs = {}

    for name, classifier_type, component_aware in configurations:
        print(f"\nRunning: {name}")
        print("-" * 65)

        predictions = []

        for index, row in data.iterrows():
            train = data.drop(index)
            test = data.loc[[index]]

            if classifier_type == "lr":
                classifier = LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=42,
                )
            else:
                classifier = LinearSVC(
                    class_weight="balanced",
                    random_state=42,
                    max_iter=10000,
                )

            model = create_model(
                classifier,
                component_aware,
            )

            if component_aware:
                X_train = train[
                    ["rfr_desc", "component_category"]
                ]
                X_test = test[
                    ["rfr_desc", "component_category"]
                ]
            else:
                X_train = train["rfr_desc"]
                X_test = test["rfr_desc"]

            model.fit(X_train, train["fault_family"])

            prediction = model.predict(X_test)[0]

            predictions.append({
                "description": row["rfr_desc"],
                "component_category": row["component_category"],
                "actual_fault_family": row["fault_family"],
                "predicted_fault_family": prediction,
                "correct": prediction == row["fault_family"],
            })

            if (index + 1) % 20 == 0:
                print(
                    f"Processed {index + 1}/{len(data)} descriptions"
                )

        prediction_df = pd.DataFrame(predictions)
        prediction_outputs[name] = prediction_df

        actual = prediction_df["actual_fault_family"]
        predicted = prediction_df["predicted_fault_family"]

        labels = sorted(data["fault_family"].unique())

        metrics = {
            "experiment": name,
            "accuracy": float(
                accuracy_score(actual, predicted)
            ),
            "macro_precision": float(
                precision_score(
                    actual,
                    predicted,
                    labels=labels,
                    average="macro",
                    zero_division=0,
                )
            ),
            "macro_recall": float(
                recall_score(
                    actual,
                    predicted,
                    labels=labels,
                    average="macro",
                    zero_division=0,
                )
            ),
            "macro_f1": float(
                f1_score(
                    actual,
                    predicted,
                    labels=labels,
                    average="macro",
                    zero_division=0,
                )
            ),
            "correct_predictions": int(
                prediction_df["correct"].sum()
            ),
            "descriptions_evaluated": len(prediction_df),
            "fault_families": len(labels),
        }

        all_results.append(metrics)

        safe_name = (
            name.lower()
            .replace(" ", "_")
            .replace("-", "")
        )

        prediction_df.to_csv(
            RESULTS_DIR / f"{safe_name}_predictions.csv",
            index=False,
        )

    results_df = pd.DataFrame(all_results)

    results_df.to_csv(
        RESULTS_DIR / "model_comparison.csv",
        index=False,
    )

    with open(
        RESULTS_DIR / "model_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(all_results, file, indent=4)

    print("\nFINAL MODEL COMPARISON")
    print("=" * 100)
    print(
        results_df[
            [
                "experiment",
                "accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
                "correct_predictions",
            ]
        ].to_string(index=False)
    )

    print("\nResults saved to:")
    print(RESULTS_DIR)

    print("\nLinearSVC comparison completed successfully.")


if __name__ == "__main__":
    main()
