
from pathlib import Path
import json

import joblib
import pandas as pd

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


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "modeling"
RESULTS_DIR = DATA_DIR / "results"
MODEL_DIR = PROJECT_ROOT / "models"

TRAIN_PATH = DATA_DIR / "fault_classification_train.parquet"
TEST_PATH = DATA_DIR / "fault_classification_test.parquet"

MODEL_PATH = MODEL_DIR / "tfidf_logistic_regression.joblib"


def load_data():
    print("Loading datasets...")

    train = pd.read_parquet(TRAIN_PATH)
    test = pd.read_parquet(TEST_PATH)

    required_columns = {"rfr_desc", "fault_family"}

    for name, dataset in [("Training", train), ("Testing", test)]:
        missing = required_columns - set(dataset.columns)

        if missing:
            raise ValueError(
                f"{name} dataset is missing columns: {missing}"
            )

    # Keep one example per unique description.
    # Each description must have exactly one target family.
    train = train[["rfr_desc", "fault_family"]].drop_duplicates()
    test = test[["rfr_desc", "fault_family"]].drop_duplicates()

    if train["rfr_desc"].duplicated().any():
        raise ValueError(
            "A training description maps to multiple fault families."
        )

    if test["rfr_desc"].duplicated().any():
        raise ValueError(
            "A testing description maps to multiple fault families."
        )

    train = train.dropna()
    test = test.dropna()

    return train, test


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    train, test = load_data()

    X_train = train["rfr_desc"].astype(str)
    y_train = train["fault_family"].astype(str)

    X_test = test["rfr_desc"].astype(str)
    y_test = test["fault_family"].astype(str)

    print("\nDATASET INFORMATION")
    print("=" * 65)
    print(f"Unique training descriptions: {len(X_train)}")
    print(f"Unique testing descriptions:  {len(X_test)}")
    print(f"Training fault families:      {y_train.nunique()}")
    print(f"Testing fault families:       {y_test.nunique()}")

    if set(y_train.unique()) != set(y_test.unique()):
        raise ValueError(
            "Training and testing fault families do not match."
        )

    print("\nTRAINING TF-IDF + LOGISTIC REGRESSION")
    print("=" * 65)

    model = Pipeline([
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

    model.fit(X_train, y_train)

    print("Training completed.")

    print("\nEVALUATING MODEL")
    print("=" * 65)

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
        "training_descriptions": len(X_train),
        "testing_descriptions": len(X_test),
        "fault_families": int(y_train.nunique()),
    }

    for metric, value in metrics.items():
        if isinstance(value, float):
            print(f"{metric}: {value:.4f}")
        else:
            print(f"{metric}: {value}")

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

    report_df = pd.DataFrame(report).transpose()
    report_df.to_csv(
        RESULTS_DIR / "classification_report.csv"
    )

    print("\nCONFUSION MATRIX")
    print("=" * 65)

    labels = sorted(y_train.unique())

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=labels,
    )

    confusion_df = pd.DataFrame(
        matrix,
        index=labels,
        columns=labels,
    )

    confusion_df.to_csv(
        RESULTS_DIR / "confusion_matrix.csv"
    )

    prediction_df = pd.DataFrame({
        "actual_fault_family": y_test.values,
        "predicted_fault_family": predictions,
        "description": X_test.values,
        "correct": y_test.values == predictions,
    })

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

    print("\nSAVED OUTPUTS")
    print("=" * 65)
    print(f"Model: {MODEL_PATH}")
    print(f"Results: {RESULTS_DIR}")

    print("\nBaseline experiment completed successfully.")


if __name__ == "__main__":
    main()
