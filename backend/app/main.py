
from functools import lru_cache
from pathlib import Path
from typing import Literal
import os
import re
import time
import joblib
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from app.symptom_nlp import match_vehicle_symptoms_semantically
from app.services.diagnostic_engine import (
    get_faults_for_categories,
    get_components_for_faults,
    rank_faults_by_symptoms,
)


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "component_aware_logistic_regression.joblib"
)

# Load API credentials from the project's .env file.
load_dotenv(PROJECT_ROOT / ".env")

DVLA_API_KEY = os.getenv("DVLA_API_KEY")
DVLA_API_URL = os.getenv("DVLA_API_URL")

# DVSA MOT History API configuration.
DVSA_CLIENT_ID = os.getenv("DVSA_CLIENT_ID")
DVSA_CLIENT_SECRET = os.getenv("DVSA_CLIENT_SECRET")
DVSA_API_KEY = os.getenv("DVSA_API_KEY")
DVSA_SCOPE = os.getenv("DVSA_SCOPE")
DVSA_TOKEN_URL = os.getenv("DVSA_TOKEN_URL")

DVSA_MOT_API_URL = (
    "https://history.mot.api.gov.uk/"
    "v1/trade/vehicles/registration"
)

# Cached OAuth access token.
_dvsa_access_token = None
_dvsa_token_expires_at = 0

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

class VehicleLookupRequest(BaseModel):
    registration: str = Field(
        ...,
        min_length=2,
        max_length=10,
        description="UK vehicle registration number.",
    )

    @field_validator("registration")
    @classmethod
    def validate_registration(cls, value: str) -> str:
        value = re.sub(r"\s+", "", value).upper()

        if not re.fullmatch(r"[A-Z0-9]{2,8}", value):
            raise ValueError(
                "Please enter a valid vehicle registration."
            )

        return value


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

class SymptomAnalysisRequest(BaseModel):
    description: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Driver-reported vehicle symptoms.",
    )

    timing: str = Field(
        ...,
        min_length=1,
        description="When the symptom occurs.",
    )

    severity: Literal["Mild", "Moderate", "Severe"] = Field(
        ...,
        description="Driver-reported symptom severity.",
    )

    vehicle: dict | None = Field(
        default=None,
        description="Optional vehicle information from DVLA lookup.",
    )

    @field_validator("description", "timing")
    @classmethod
    def validate_text_fields(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("This field cannot be empty.")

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
# BASELINE DRIVER SYMPTOM MATCHING RULES
# ============================================================

SYMPTOM_FAULT_RULES = {
    "Braking system": [
        "grinding when braking",
        "squeaking when braking",
        "brake noise",
        "brake pedal",
        "brakes feel soft",
        "brakes feel very soft",
        "brakes feel spongy",
        "braking vibration",
        "car takes longer to stop",
        "brake fluid",
        "brake warning light",
    ],

    "Engine": [
        "engine knocking",
      "engine misfire",
     "engine shaking",
     "loss of power",
     "rough idling",
     "engine warning light",
     "engine overheating",
     "difficulty starting",
     "difficulty starting the car",
      "struggles to start",
      "struggling to start",
      "hard to start",
      "hard starting",
      "takes several attempts to start",
      "engine stalling",
       "engine won't start",
       "engine will not start",
       "car won't start",
       "car will not start",
      "engine cuts out",
      "engine running rough",
      "rough engine",
    ],

    "Electrical system": [
        "battery warning light",
        "electrical fault",
        "lights flickering",
        "dashboard lights",
        "alternator",
        "battery keeps dying",
        "electrical components",
        "battery keeps losing charge",
        "battery losing charge",
        "battery goes flat",
        "battery repeatedly goes flat",
        "battery not charging",
        "car battery not charging",
        "electrical power loss",
        "electrical system failure",
        "lights keep flickering",
        "dashboard warning lights",
    ],

    "Suspension": [
        "bumpy ride",
        "knocking over bumps",
        "suspension noise",
        "car bouncing",
        "uneven ride",
        "vehicle leaning",
        "clunking noise",
      "clunking sound",
      "clunking when going over bumps",
      "clunking over bumps",
      "banging over bumps",
      "rattling over bumps",
      "car feels unstable",
        "excessive bouncing",
        "car dips when braking",
     "car leans when turning",
    ],

    "Steering": [
        "steering wheel vibration",
      "steering feels heavy",
     "steering pulling",
     "difficulty steering",
     "loose steering",
     "steering wheel shaking",
     "steering wheel feels stiff",
     "steering feels stiff",
     "hard to turn",
     "difficult to turn the wheel",
     "wheel is difficult to turn",
     "car pulls to one side",
     "vehicle pulls to one side",
     "steering is unresponsive",
     "steering wheel is loose",
    ],

    "Tyres and wheels": [
        "tyre pressure",
        "tire pressure",
        "uneven tyre wear",
        "uneven tire wear",
        "flat tyre",
        "flat tire",
        "wheel vibration",
        "wheel balancing",
        "tyres wearing unevenly",
        "tires wearing unevenly",
        "tyres are wearing unevenly",
        "tires are wearing unevenly",
        "tyre keeps losing pressure",
        "tire keeps losing pressure",
        "punctured tyre",
        "punctured tire",
        "worn tyres",
        "worn tires",
        "damaged tyre",
        "damaged tire",
    ],

    "Cooling system": [
        "coolant leak",
        "coolant warning",
        "temperature warning",
        "engine temperature",
        "radiator leak",
        "overheating",
        "temperature gauge keeps climbing",
        "temperature gauge rising",
        "temperature gauge going up",
        "engine temperature rising",
        "engine getting too hot",
        "car getting too hot",
        "coolant level dropping",
        "losing coolant",
        "coolant running low",
        "radiator overheating",
    ],

    "Exhaust system": [
        "exhaust noise",
        "smoke from exhaust",
        "exhaust fumes",
        "exhaust leak",
        "burning smell",
        "strong smell of fumes",
        "smell of fumes inside the car",
        "fumes inside the car",
        "exhaust smell inside",
        "smoke coming from exhaust",
        "excessive exhaust smoke",
        "loud exhaust",
        "exhaust sounds louder",
        "smell of burning",
    ],

    "Transmission": [
        "difficulty changing gears",
        "gear slipping",
        "gearbox noise",
        "transmission noise",
        "clutch slipping",
        "clutch pedal",
        "gearbox slips out of gear",
        "slips out of gear",
        "car slipping out of gear",
        "difficulty selecting gears",
        "hard to change gears",
        "gears are difficult to change",
        "gear changes are rough",
        "jerking when changing gears",
        "transmission slipping",
        "clutch feels soft",
        "clutch pedal feels soft",
    ],
}

def match_vehicle_symptoms(
    description: str,
    timing: str,
    severity: str,
) -> list[dict]:
    """
    Match driver-reported symptoms against baseline
    keyword rules and return ranked candidate fault categories.
    """

    text = f"{description} {timing}".lower()

    matches = []

    negation_terms = [
        "no",
        "not",
        "never",
        "without",
        "doesn't",
        "does not",
        "isn't",
        "is not",
        "haven't",
        "have not",
    ]

    for fault_category, keywords in SYMPTOM_FAULT_RULES.items():
        matched_keywords = []

        for keyword in keywords:
            keyword_position = text.find(keyword)

            if keyword_position == -1:
                continue

            # Extract the text immediately before the keyword.
            preceding_text = text[:keyword_position]

            # Limit negation checking to the current symptom phrase.
            preceding_text = preceding_text.rsplit(" and ", 1)[-1]

            preceding_words = preceding_text.split()[-3:]

            if any(
                negation in preceding_words
                for negation in negation_terms
            ):
                continue

            matched_keywords.append(keyword)

        if matched_keywords:
            matches.append({
                "fault_category": fault_category,
                "matched_keywords": matched_keywords,
                "match_count": len(matched_keywords),
            })

    # Rank categories by the number of matched keywords.
    matches.sort(
        key=lambda item: item["match_count"],
        reverse=True,
    )

    return matches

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

def get_dvsa_access_token():
    """Retrieve and cache a DVSA OAuth access token."""

    global _dvsa_access_token
    global _dvsa_token_expires_at

    if _dvsa_access_token and time.monotonic() < _dvsa_token_expires_at:
        return _dvsa_access_token

    credentials = [
        DVSA_CLIENT_ID,
        DVSA_CLIENT_SECRET,
        DVSA_API_KEY,
        DVSA_SCOPE,
        DVSA_TOKEN_URL,
    ]

    if not all(credentials):
        raise HTTPException(
            status_code=503,
            detail="DVSA MOT history is not configured.",
        )

    payload = {
        "grant_type": "client_credentials",
        "client_id": DVSA_CLIENT_ID,
        "client_secret": DVSA_CLIENT_SECRET,
        "scope": DVSA_SCOPE,
    }

    headers = {
        "Content-Type": "application/x-www-form-urlencoded",
    }

    try:
        response = requests.post(
            DVSA_TOKEN_URL,
            data=payload,
            headers=headers,
            timeout=30,
        )

    except requests.exceptions.Timeout as error:
        raise HTTPException(
            status_code=504,
            detail="DVSA authentication timed out.",
        ) from error

    except requests.exceptions.RequestException as error:
        raise HTTPException(
            status_code=502,
            detail="Unable to connect to DVSA authentication.",
        ) from error

    if response.status_code != 200:
        raise HTTPException(
            status_code=503,
            detail="DVSA authentication failed.",
        )

    try:
        token_data = response.json()
    except ValueError as error:
        raise HTTPException(
            status_code=502,
            detail="DVSA authentication returned invalid data.",
        ) from error

    access_token = token_data.get("access_token")

    if not access_token:
        raise HTTPException(
            status_code=502,
            detail="DVSA authentication returned no access token.",
        )

    expires_in = token_data.get("expires_in", 3600)

    _dvsa_access_token = access_token
    _dvsa_token_expires_at = (
        time.monotonic() + max(int(expires_in) - 60, 0)
    )

    return _dvsa_access_token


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

# ============================================================
# DRIVER SYMPTOM ANALYSIS ENDPOINT
# ============================================================

@app.post("/api/v1/symptoms/analyse")
def analyse_vehicle_symptoms(request: SymptomAnalysisRequest):
    """
    Analyse driver-reported symptoms using semantic similarity
    to identify potential fault categories.
    """

    matches = match_vehicle_symptoms_semantically(
        description=request.description,
        timing=request.timing,
    )

    # --------------------------------------------------------
    # Retrieve and rank individual diagnostic fault candidates
    # --------------------------------------------------------

    diagnostic_results = []

    if matches:
        candidate_faults = get_faults_for_categories(matches)

        ranked_faults = rank_faults_by_symptoms(
            description=request.description,
            timing=request.timing,
            candidate_faults=candidate_faults,
        )

        available_components = get_components_for_faults(
            candidate_faults
        )

        component_lookup = {
            component["component_id"]: component
            for component in available_components
        }

        fault_lookup = {
            fault["fault_id"]: fault
            for fault in candidate_faults
        }

        for result in ranked_faults:
            fault = fault_lookup[result["fault_id"]]

            result["system"] = fault["system"]
            result["urgency"] = fault["urgency"]

            result["components"] = [
                component_lookup[component_id]
                for component_id in fault.get("component_ids", [])
                if component_id in component_lookup
            ]

            diagnostic_results.append(result)

    # --------------------------------------------------------
    # Generate severity-based urgency guidance
    # --------------------------------------------------------

    if request.severity == "Severe":
        urgency_guidance = (
            "Urgent: Stop driving when it is safe to do so "
            "and arrange an urgent professional vehicle inspection. "
            "If the vehicle may be unsafe, do not continue driving."
        )

    elif request.severity == "Moderate":
        urgency_guidance = (
            "Arrange a professional vehicle inspection soon. "
            "Avoid unnecessary journeys if the symptoms worsen."
        )

    else:
        urgency_guidance = (
            "Monitor the symptoms and arrange a routine "
            "vehicle inspection if they persist or worsen."
        )

    if not matches:
        return {
            "description": request.description,
            "timing": request.timing,
            "severity": request.severity,
            "urgency_guidance": urgency_guidance,
            "vehicle": request.vehicle,
            "matches": [],
            "diagnostic_results": [],
            "message": (
                "No sufficiently similar fault categories were identified. "
                "Try providing more detail about the symptoms."
            ),
            "disclaimer": (
                "These results are preliminary semantic similarity matches, "
                "not confirmed mechanical diagnoses. Similarity scores do "
                "not represent the probability of a fault. Results should "
                "not replace professional vehicle inspection."
            ),
        }

    return {
        "description": request.description,
        "timing": request.timing,
        "severity": request.severity,
        "urgency_guidance": urgency_guidance,
        "vehicle": request.vehicle,
        "matches": matches,
        "diagnostic_results": diagnostic_results,
        "message": (
            "Potential fault categories were identified "
            "using semantic similarity between reported symptoms "
            "and reference descriptions."
        ),
        "disclaimer": (
            "These results are preliminary semantic similarity matches, "
            "not confirmed mechanical diagnoses. Similarity scores do "
            "not represent the probability of a fault. Results should "
            "not replace professional vehicle inspection."
        ),
    }

# ============================================================
# DVLA VEHICLE LOOKUP ENDPOINT
# ============================================================

@app.post("/api/v1/vehicles/lookup")
def lookup_vehicle(request: VehicleLookupRequest):
    """
    Retrieve vehicle information using the DVLA
    Vehicle Enquiry Service.
    """

    # --------------------------------------------------------
    # Check API configuration
    # --------------------------------------------------------

    if not DVLA_API_KEY or not DVLA_API_URL:
        raise HTTPException(
            status_code=503,
            detail="DVLA vehicle lookup is not configured.",
        )

    # --------------------------------------------------------
    # Prepare DVLA request
    # --------------------------------------------------------

    headers = {
        "x-api-key": DVLA_API_KEY,
        "Content-Type": "application/json",
    }

    payload = {
        "registrationNumber": request.registration,
    }

    # --------------------------------------------------------
    # Send request to DVLA
    # --------------------------------------------------------

    try:
        response = requests.post(
            DVLA_API_URL,
            headers=headers,
            json=payload,
            timeout=15,
        )

    except requests.exceptions.Timeout as error:
        raise HTTPException(
            status_code=504,
            detail="The DVLA service took too long to respond.",
        ) from error

    except requests.exceptions.RequestException as error:
        raise HTTPException(
            status_code=502,
            detail="Unable to connect to the DVLA service.",
        ) from error

    # --------------------------------------------------------
    # Handle unsuccessful DVLA responses
    # --------------------------------------------------------

    if response.status_code in (400, 404):
        raise HTTPException(
            status_code=404,
            detail="Vehicle registration was not recognised by DVLA.",
        )

    if response.status_code in (401, 403):
        raise HTTPException(
            status_code=503,
            detail="DVLA authentication failed. Check the API configuration.",
        )

    if response.status_code == 429 or response.status_code >= 500:
        raise HTTPException(
            status_code=503,
            detail="The DVLA service is temporarily unavailable.",
        )

    if response.status_code != 200:
        raise HTTPException(
            status_code=502,
            detail="The DVLA service returned an unexpected response.",
        )

    # --------------------------------------------------------
    # Process DVLA response
    # --------------------------------------------------------

    try:
        vehicle_data = response.json()

    except ValueError as error:
        raise HTTPException(
            status_code=502,
            detail="The DVLA service returned invalid data.",
        ) from error

    if not isinstance(vehicle_data, dict):
        raise HTTPException(
            status_code=502,
            detail="The DVLA service returned an unexpected data format.",
        )

    return vehicle_data

# ============================================================
# DVSA MOT HISTORY ENDPOINT
# ============================================================

@app.post("/api/v1/vehicles/mot-history")
def get_vehicle_mot_history(request: VehicleLookupRequest):
    """
    Retrieve historical MOT tests and defect information
    using the DVSA MOT History API.
    """
    global _dvsa_access_token
    global _dvsa_token_expires_at

    from urllib.parse import quote

    # --------------------------------------------------------
    # Obtain an OAuth access token
    # --------------------------------------------------------

    access_token = get_dvsa_access_token()

    # --------------------------------------------------------
    # Prepare DVSA request
    # --------------------------------------------------------

    endpoint = (
        f"{DVSA_MOT_API_URL}/"
        f"{quote(request.registration, safe='')}"
    )

    headers = {
        "Authorization": f"Bearer {access_token}",
        "X-API-Key": DVSA_API_KEY,
        "Accept": "application/json",
    }

    # --------------------------------------------------------
    # Request MOT history
    # --------------------------------------------------------

    try:
        response = requests.get(
            endpoint,
            headers=headers,
            timeout=30,
        )

        # If the access token has expired, refresh it and retry once.
        if response.status_code == 401:
            _dvsa_access_token = None
            _dvsa_token_expires_at = 0

            access_token = get_dvsa_access_token()
            headers["Authorization"] = f"Bearer {access_token}"

            response = requests.get(
                endpoint,
                headers=headers,
                timeout=30,
            )

    except requests.exceptions.Timeout as error:
        raise HTTPException(
            status_code=504,
            detail="The DVSA MOT history service timed out.",
        ) from error

    except requests.exceptions.RequestException as error:
        raise HTTPException(
            status_code=502,
            detail="Unable to connect to the DVSA MOT history service.",
        ) from error

    # --------------------------------------------------------
    # Handle unsuccessful responses
    # --------------------------------------------------------

    if response.status_code == 404:
        raise HTTPException(
            status_code=404,
            detail="No MOT history was found for this registration.",
        )

    if response.status_code in (401, 403):
        raise HTTPException(
            status_code=503,
            detail="DVSA authentication failed when retrieving MOT history.",
        )

    if response.status_code == 429 or response.status_code >= 500:
        raise HTTPException(
            status_code=503,
            detail="The DVSA MOT history service is temporarily unavailable.",
        )

    if response.status_code != 200:
        raise HTTPException(
            status_code=502,
            detail="The DVSA service returned an unexpected response.",
        )

    # --------------------------------------------------------
    # Process MOT history response
    # --------------------------------------------------------

    try:
        mot_data = response.json()

    except ValueError as error:
        raise HTTPException(
            status_code=502,
            detail="The DVSA service returned invalid data.",
        ) from error

    if not isinstance(mot_data, (dict, list)):
        raise HTTPException(
            status_code=502,
            detail="The DVSA service returned an unexpected data format.",
        )

    return mot_data