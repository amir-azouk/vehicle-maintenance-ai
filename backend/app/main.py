
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "component_aware_logistic_regression.joblib"
)

ComponentCategory = Literal[
    "Brakes",
    "Suspension",
    "Tyres",
    "Lighting",
    "Steering",
    "Visibility",
]


app = FastAPI(
    title="Vehicle Maintenance AI API",
    description="API for MOT defect classification and vehicle maintenance features.",
    version="0.1.0",
)


class DefectPredictionRequest(BaseModel):
    description: str = Field(
        min_length=1,
        max_length=1000,
        description="The MOT defect description.",
    )

    component_category: ComponentCategory

    @field_validator("description")
    @classmethod
    def validate_description(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Description cannot be empty.")

        return value


class FaultPrediction(BaseModel):
    fault_family: str
    model_score: float


class DefectPredictionResponse(BaseModel):
    description: str
    component_category: str
    predicted_fault_family: str
    model_score: float
    alternative_predictions: list[FaultPrediction]
    disclaimer: str


@lru_cache(maxsize=1)
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found at: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


@app.get("/")
def root():
    return {
        "message": "Vehicle Maintenance AI API is running."
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_available": MODEL_PATH.exists(),
    }


@app.post(
    "/api/v1/mot/predict",
    response_model=DefectPredictionResponse,
)
def predict_mot_defect(request: DefectPredictionRequest):

    try:
        model = load_model()

        input_data = pd.DataFrame(
            [
                {
                    "rfr_desc": request.description,
                    "component_category": request.component_category,
                }
            ]
        )

        probabilities = model.predict_proba(input_data)[0]
        classes = model.classes_

        ranked_predictions = sorted(
            zip(classes, probabilities),
            key=lambda item: item[1],
            reverse=True,
        )

        predicted_family, predicted_score = ranked_predictions[0]

        alternatives = [
            FaultPrediction(
                fault_family=str(family),
                model_score=round(float(score), 4),
            )
            for family, score in ranked_predictions[1:4]
        ]

        return DefectPredictionResponse(
            description=request.description,
            component_category=request.component_category,
            predicted_fault_family=str(predicted_family),
            model_score=round(float(predicted_score), 4),
            alternative_predictions=alternatives,
            disclaimer=(
                "These are machine-learning predictions based on MOT "
                "defect data. They are not confirmed mechanical diagnoses."
            ),
        )

    except FileNotFoundError as error:
        raise HTTPException(
            status_code=503,
            detail=str(error),
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}",
        )
