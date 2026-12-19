
from pathlib import Path
import json

import duckdb
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "modeling"
RESULTS_DIR = DATA_DIR / "results" / "component_aware"
MODEL_DIR = PROJECT_ROOT / "models"

TRAIN_PATH = DATA_DIR / "fault_classification_train.parquet"
TEST_PATH = DATA_DIR / "fault_classification_test.parquet"

MODEL_PATH = MODEL_DIR / "component_aware_logistic_regression.joblib"


def load_unique_data():
    print("Loading unique descriptions using DuckDB...")

    con = duckdb.connect()

    train = con.execute(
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

    test = con.execute(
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
        [str(TEST_PATH)],
    ).df()

    con.close()

    for name, dataset in [("Training", train), ("Testing", test)]:
        if dataset["rfr_desc"].duplicated().any():
            raise ValueError(
                f"{name} descriptions map to multiple records."
            )

    return train, test


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    train, test = load_unique_data()

    X_train = train[["rfr_desc", "component_category"]]
    y_train = train["fault_family"]

    X_test = test[["rfr_desc", "component_category"]]
    y_test = test["fault_family"]

    if set(y_train.unique()) != set(y_test.unique()):
        raise ValueError("Training and testing families do not match.")

    print("\nDATASET INFORMATION")
    print("=" * 65)
    print(f"Training descriptions: {len(train)}")
    print(f"Testing descriptions:  {len(test)}")
    print(f"Fault families:        {y_train.nunique()}")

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

    model = Pipeline([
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

    print("\nTRAINING COMPONENT-AWARE MODEL")
    print("=" * 65)

    model.fit(X_train, y_train)

    print("Training completed.")

    predictions = model.predict(X_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "macro_precision": float(
            precision_score(
                y_test, predictions,
                average="macro", zero_division=0
            )
        ),
        "macro_recall": float(
            recall_score(
                y_test, predictions,
                average="macro", zero_division=0
            )
        ),
        "macro_f1": float(
            f1_score(
                y_test, predictions,
                average="macro", zero_division=0
            )
        ),
        "training_descriptions": len(train),
        "testing_descriptions": len(test),
        "fault_families": int(y_train.nunique()),
    }

    print("\nEVALUATION RESULTS")
    print("=" * 65)

    for name, value in metrics.items():
        if isinstance(value, float):
            print(f"{name}: {value:.4f}")
        else:
            print(f"{name}: {value}")

    print("\nCLASSIFICATION REPORT")
    print("=" * 65)

    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0,
    )

    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0,
        )
    )

    pd.DataFrame(report).transpose().to_csv(
        RESULTS_DIR / "classification_report.csv"
    )

    labels = sorted(y_train.unique())

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=labels,
    )

    pd.DataFrame(
        matrix,
        index=labels,
        columns=labels,
    ).to_csv(RESULTS_DIR / "confusion_matrix.csv")

    prediction_df = test.copy()
    prediction_df["predicted_fault_family"] = predictions
    prediction_df["correct"] = (
        prediction_df["fault_family"] == predictions
    )

    prediction_df.to_csv(
        RESULTS_DIR / "test_predictions.csv",
        index=False,
    )

    with open(
        RESULTS_DIR / "model_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metrics, file, indent=4)

    joblib.dump(model, MODEL_PATH)

    print("\nOUTPUTS SAVED")
    print("=" * 65)
    print(f"Model: {MODEL_PATH}")
    print(f"Results: {RESULTS_DIR}")

    print("\nComponent-aware experiment completed successfully.")


if __name__ == "__main__":
    main()
