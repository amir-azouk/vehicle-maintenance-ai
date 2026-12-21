
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "component_aware_logistic_regression.joblib"
)


# ============================================================
# SUPPORTED COMPONENT CATEGORIES
# ============================================================

ComponentCategory = Literal[
    "Brakes",
    "Suspension",
    "Tyres",
    "Lighting",
    "Steering",
    "Visibility",
]


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="Vehicle Maintenance AI API",
    description=(
        "API for MOT defect classification "
        "and vehicle maintenance features."
    ),
    version="0.1.0",
)

# ============================================================
# CORS CONFIGURATION
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================
# REQUEST AND RESPONSE SCHEMAS
# ============================================================

class DefectPredictionRequest(BaseModel):
    description: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="The MOT defect description.",
    )

    component_category: ComponentCategory = Field(
        ...,
        description="The DVSA vehicle inspection component category.",
    )

    @field_validator("description")
    @classmethod
    def validate_description(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError(
                "Description cannot be empty or contain only whitespace."
            )

        return value


class FaultPrediction(BaseModel):
    fault_family: str
    ranking_score: float


class DefectPredictionResponse(BaseModel):
    description: str
    component_category: str

    predicted_fault_family: str
    ranking_score: float

    alternative_predictions: list[FaultPrediction]

    score_explanation: str

    disclaimer: str


# ============================================================
# MODEL LOADING
# ============================================================

@lru_cache(maxsize=1)
def load_model():
    """
    Load the trained component-aware classification model.

    The model is cached after the first successful load
    to avoid loading it again for every API request.
    """

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found at: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


# ============================================================
# ROOT ENDPOINT
# ============================================================

@app.get("/")
def root():
    return {
        "message": "Vehicle Maintenance AI API is running.",
        "version": "0.1.0",
    }


# ============================================================
# HEALTH CHECK ENDPOINT
# ============================================================

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_available": MODEL_PATH.exists(),
    }


# ============================================================
# MOT DEFECT PREDICTION ENDPOINT
# ============================================================

@app.post(
    "/api/v1/mot/predict",
    response_model=DefectPredictionResponse,
)
def predict_mot_defect(request: DefectPredictionRequest):
    """
    Classify an MOT defect description into ranked
    candidate fault families.

    The model uses:
    - MOT defect description
    - DVSA component category

    The returned ranking scores are uncalibrated model
    outputs and must not be interpreted as probabilities
    of confirmed mechanical faults.
    """

    # --------------------------------------------------------
    # Load trained model
    # --------------------------------------------------------

    try:
        model = load_model()

    except FileNotFoundError as error:
        raise HTTPException(
            status_code=503,
            detail=str(error),
        ) from error

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="An error occurred while loading the prediction model.",
        ) from error

    # --------------------------------------------------------
    # Prepare model input
    # --------------------------------------------------------

    input_data = pd.DataFrame(
        [
            {
                "rfr_desc": request.description,
                "component_category": request.component_category,
            }
        ]
    )

    # --------------------------------------------------------
    # Generate predictions
    # --------------------------------------------------------

    try:
        prediction_probabilities = model.predict_proba(input_data)

        predicted_classes = model.classes_

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="An error occurred while generating predictions.",
        ) from error

    # --------------------------------------------------------
    # Rank candidate fault families
    # --------------------------------------------------------

    scores = np.asarray(
        prediction_probabilities[0],
        dtype=float,
    )

    ranked_indices = scores.argsort()[::-1]

    top_index = ranked_indices[0]

    predicted_fault_family = str(
        predicted_classes[top_index]
    )

    predicted_score = float(
        scores[top_index]
    )

    # --------------------------------------------------------
    # Generate alternative predictions
    # --------------------------------------------------------

    alternative_predictions = []

    for index in ranked_indices[1:4]:

        alternative_predictions.append(
            FaultPrediction(
                fault_family=str(predicted_classes[index]),
                ranking_score=round(
                    float(scores[index]),
                    4,
                ),
            )
        )

    # --------------------------------------------------------
    # Return response
    # --------------------------------------------------------

    return DefectPredictionResponse(
        description=request.description,
        component_category=request.component_category,

        predicted_fault_family=predicted_fault_family,

        ranking_score=round(
            predicted_score,
            4,
        ),

        alternative_predictions=alternative_predictions,

        score_explanation=(
            "Ranking scores are uncalibrated model outputs "
            "used to order candidate fault families. They "
            "are not probabilities that a vehicle has a "
            "particular mechanical fault."
        ),

        disclaimer=(
            "These results are based on historical MOT "
            "inspection data and represent potential defect "
            "classifications, not confirmed mechanical "
            "diagnoses. Predictions should not replace "
            "professional vehicle inspection or advice."
        ),
    )
