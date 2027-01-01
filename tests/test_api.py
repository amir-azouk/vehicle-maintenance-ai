
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app import main


client = TestClient(main.app)


class MockModel:
    classes_ = [
        "Ball joints",
        "Suspension pins and bushes",
    ]

    def predict_proba(self, input_data):
        assert isinstance(input_data, pd.DataFrame)
        assert input_data.iloc[0]["rfr_desc"] == (
            "swivel pin and/or bush excessively worn"
        )
        assert input_data.iloc[0]["component_category"] == "Suspension"

        return [[0.25, 0.75]]


def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["message"] == (
        "Vehicle Maintenance AI API is running."
    )


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_available"] == main.MODEL_PATH.exists()


def test_successful_mot_prediction(monkeypatch):
    monkeypatch.setattr(
        main,
        "load_model",
        lambda: MockModel(),
    )

    response = client.post(
        "/api/v1/mot/predict",
        json={
            "description": "swivel pin and/or bush excessively worn",
            "component_category": "Suspension",
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["predicted_fault_family"] == (
        "Suspension pins and bushes"
    )
    assert result["ranking_score"] == 0.75
    assert "not probabilities" in result["score_explanation"]    
    assert len(result["alternative_predictions"]) == 1
    assert "not confirmed mechanical diagnoses" in result["disclaimer"]


def test_invalid_component_category():
    response = client.post(
        "/api/v1/mot/predict",
        json={
            "description": "brake pads excessively worn",
            "component_category": "Engine",
        },
    )

    assert response.status_code == 422


def test_empty_description():
    response = client.post(
        "/api/v1/mot/predict",
        json={
            "description": "",
            "component_category": "Brakes",
        },
    )

    assert response.status_code == 422


def test_whitespace_description():
    response = client.post(
        "/api/v1/mot/predict",
        json={
            "description": "   ",
            "component_category": "Brakes",
        },
    )

    assert response.status_code == 422


def test_missing_model_returns_service_unavailable(monkeypatch):
    def raise_model_error():
        raise FileNotFoundError("Test model not found.")

    monkeypatch.setattr(
        main,
        "load_model",
        raise_model_error,
    )

    response = client.post(
        "/api/v1/mot/predict",
        json={
            "description": "brake pads excessively worn",
            "component_category": "Brakes",
        },
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "Test model not found."

# ============================================================
# DRIVER SYMPTOM ANALYSIS TESTS
# ============================================================

def test_successful_symptom_analysis():
    response = client.post(
        "/api/v1/symptoms/analyse",
        json={
            "description": "Engine knocking and brake warning light",
            "timing": "While driving",
            "severity": "Moderate",
            "vehicle": {
                "make": "Ford",
                "registration": "AB12CDE",
                "year": 2018,
            },
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["description"] == "Engine knocking and brake warning light"
    assert data["timing"] == "While driving"
    assert data["severity"] == "Moderate"

    assert data["vehicle"]["make"] == "Ford"

    assert len(data["matches"]) == 2

    categories = [
        match["fault_category"]
        for match in data["matches"]
    ]

    assert "Engine" in categories
    assert "Braking system" in categories

    assert data["disclaimer"]

def test_symptom_analysis_ignores_negated_symptoms():
    response = client.post(
        "/api/v1/symptoms/analyse",
        json={
            "description": "There is no engine knocking",
            "timing": "While driving",
            "severity": "Mild",
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["matches"] == []


def test_symptom_analysis_with_no_matches():
    response = client.post(
        "/api/v1/symptoms/analyse",
        json={
            "description": "The car feels unusual",
            "timing": "All the time",
            "severity": "Mild",
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["matches"] == []
    assert "No sufficiently similar fault categories" in data["message"]


def test_symptom_analysis_rejects_empty_description():
    response = client.post(
        "/api/v1/symptoms/analyse",
        json={
            "description": "",
            "timing": "While driving",
            "severity": "Moderate",
        },
    )

    assert response.status_code == 422

def test_symptom_analysis_recognises_alternative_phrasing():
    response = client.post(
        "/api/v1/symptoms/analyse",
        json={
            "description": "My car struggles to start in the morning",
            "timing": "When the engine is cold",
            "severity": "Moderate",
        },
    )

    assert response.status_code == 200

    data = response.json()

    categories = [
        match["fault_category"]
        for match in data["matches"]
    ]

    assert "Engine" in categories

def test_symptom_analysis_recognises_braking_phrases():
    response = client.post(
        "/api/v1/symptoms/analyse",
        json={
            "description": "The car takes longer to stop than usual",
            "timing": "When pressing the brake pedal",
            "severity": "Severe",
        },
    )

    assert response.status_code == 200

    categories = [
        match["fault_category"]
        for match in response.json()["matches"]
    ]

    assert "Braking system" in categories

def test_symptom_analysis_recognises_intensified_braking_phrases():
    response = client.post(
        "/api/v1/symptoms/analyse",
        json={
            "description": "The brakes feel very soft",
            "timing": "When braking",
            "severity": "Moderate",
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert len(data["matches"]) > 0

    categories = [
        match["fault_category"]
        for match in data["matches"]
    ]

    assert "Braking system" in categories


def test_symptom_analysis_recognises_steering_phrases():
    response = client.post(
        "/api/v1/symptoms/analyse",
        json={
            "description": "The steering wheel feels stiff and hard to turn",
            "timing": "At low speeds",
            "severity": "Moderate",
        },
    )

    assert response.status_code == 200

    categories = [
        match["fault_category"]
        for match in response.json()["matches"]
    ]

    assert "Steering" in categories


def test_symptom_analysis_recognises_suspension_phrases():
    response = client.post(
        "/api/v1/symptoms/analyse",
        json={
            "description": "There is a loud clunking sound when going over bumps",
            "timing": "On uneven roads",
            "severity": "Moderate",
        },
    )

    assert response.status_code == 200

    categories = [
        match["fault_category"]
        for match in response.json()["matches"]
    ]

    assert "Suspension" in categories

def test_symptom_analysis_rejects_empty_timing():
    response = client.post(
        "/api/v1/symptoms/analyse",
        json={
            "description": "Engine knocking",
            "timing": "   ",
            "severity": "Moderate",
        },
    )

    assert response.status_code == 422


def test_symptom_analysis_rejects_invalid_severity():
    response = client.post(
        "/api/v1/symptoms/analyse",
        json={
            "description": "Engine knocking",
            "timing": "While driving",
            "severity": "Very severe",
        },
    )

    assert response.status_code == 422

def test_symptom_analysis_recognises_electrical_phrases():
    response = client.post(
        "/api/v1/symptoms/analyse",
        json={
            "description": "My battery keeps losing charge overnight",
            "timing": "After the car has been parked",
            "severity": "Moderate",
        },
    )

    assert response.status_code == 200

    categories = [
        match["fault_category"]
        for match in response.json()["matches"]
    ]

    assert "Electrical system" in categories


def test_symptom_analysis_recognises_tyre_phrases():
    response = client.post(
        "/api/v1/symptoms/analyse",
        json={
            "description": "The tyres are wearing unevenly",
            "timing": "During normal driving",
            "severity": "Moderate",
        },
    )

    assert response.status_code == 200

    categories = [
        match["fault_category"]
        for match in response.json()["matches"]
    ]

    assert "Tyres and wheels" in categories


def test_symptom_analysis_recognises_cooling_phrases():
    response = client.post(
        "/api/v1/symptoms/analyse",
        json={
            "description": "The temperature gauge keeps climbing",
            "timing": "After driving for a while",
            "severity": "Severe",
        },
    )

    assert response.status_code == 200

    categories = [
        match["fault_category"]
        for match in response.json()["matches"]
    ]

    assert "Cooling system" in categories


def test_symptom_analysis_recognises_exhaust_phrases():
    response = client.post(
        "/api/v1/symptoms/analyse",
        json={
            "description": "There is a strong smell of fumes inside the car",
            "timing": "While driving",
            "severity": "Severe",
        },
    )

    assert response.status_code == 200

    categories = [
        match["fault_category"]
        for match in response.json()["matches"]
    ]

    assert "Exhaust system" in categories


def test_symptom_analysis_recognises_transmission_phrases():
    response = client.post(
        "/api/v1/symptoms/analyse",
        json={
            "description": "The gearbox slips out of gear",
            "timing": "When accelerating",
            "severity": "Moderate",
        },
    )

    assert response.status_code == 200

    categories = [
        match["fault_category"]
        for match in response.json()["matches"]
    ]

    assert "Transmission" in categories

def test_severe_symptoms_return_urgent_guidance():
    response = client.post(
        "/api/v1/symptoms/analyse",
        json={
            "description": "The brakes feel very soft",
            "timing": "While driving",
            "severity": "Severe",
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["severity"] == "Severe"
    assert data["urgency_guidance"]
    assert "urgent" in data["urgency_guidance"].lower()

# ============================================================
# DVSA MOT HISTORY TESTS
# ============================================================

class MockDVSAResponse:
    def __init__(self, status_code, data=None):
        self.status_code = status_code
        self.data = data

    def json(self):
        if self.data is None:
            raise ValueError("Invalid JSON response.")

        return self.data


def test_successful_mot_history_retrieval(monkeypatch):
    mock_mot_history = [
        {
            "registration": "PX24XRB",
            "make": "LAND ROVER",
            "motTests": [
                {
                    "completedDate": "2026.01.10",
                    "testResult": "PASSED",
                    "odometerValue": "12000",
                    "defects": [],
                }
            ],
        }
    ]

    monkeypatch.setattr(
        main,
        "get_dvsa_access_token",
        lambda: "test-access-token",
    )

    def mock_get(url, headers, timeout):
        assert "PX24XRB" in url
        assert headers["Authorization"] == "Bearer test-access-token"
        assert headers["X-API-Key"] == main.DVSA_API_KEY
        assert timeout == 30

        return MockDVSAResponse(200, mock_mot_history)

    monkeypatch.setattr(main.requests, "get", mock_get)

    response = client.post(
        "/api/v1/vehicles/mot-history",
        json={"registration": "PX24 XRB"},
    )

    assert response.status_code == 200
    assert response.json()[0]["make"] == "LAND ROVER"
    assert response.json()[0]["motTests"][0]["testResult"] == "PASSED"

def test_mot_history_retries_after_unauthorised_response(monkeypatch):
    mock_mot_history = [
        {
            "registration": "PX24XRB",
            "make": "LAND ROVER",
            "motTests": [
                {
                    "completedDate": "2026-01-10",
                    "testResult": "PASSED",
                    "odometerValue": "12000",
                    "defects": [],
                }
            ],
        }
    ]

    tokens = iter([
        "expired-access-token",
        "fresh-access-token",
    ])

    token_requests = []

    def mock_get_token():
        token_requests.append(True)
        return next(tokens)

    monkeypatch.setattr(
        main,
        "get_dvsa_access_token",
        mock_get_token,
    )

    responses = [
        MockDVSAResponse(401),
        MockDVSAResponse(200, mock_mot_history),
    ]

    request_headers = []

    def mock_get(url, headers, timeout):
        request_headers.append(headers.copy())

        assert "PX24XRB" in url
        assert timeout == 30

        return responses.pop(0)

    monkeypatch.setattr(
        main.requests,
        "get",
        mock_get,
    )

    response = client.post(
        "/api/v1/vehicles/mot-history",
        json={"registration": "PX24 XRB"},
    )

    assert response.status_code == 200

    assert len(token_requests) == 2
    assert len(request_headers) == 2

    assert request_headers[0]["Authorization"] == (
        "Bearer expired-access-token"
    )

    assert request_headers[1]["Authorization"] == (
        "Bearer fresh-access-token"
    )

    assert response.json()[0]["make"] == "LAND ROVER"

def test_invalid_mot_history_registration():
    response = client.post(
        "/api/v1/vehicles/mot-history",
        json={"registration": "INVALID REG"},
    )

    assert response.status_code == 422


def test_mot_history_not_found(monkeypatch):
    monkeypatch.setattr(
        main,
        "get_dvsa_access_token",
        lambda: "test-access-token",
    )

    monkeypatch.setattr(
        main.requests,
        "get",
        lambda *args, **kwargs: MockDVSAResponse(404),
    )

    response = client.post(
        "/api/v1/vehicles/mot-history",
        json={"registration": "PX24 XRB"},
    )

    assert response.status_code == 404


def test_mot_history_api_unavailable(monkeypatch):
    monkeypatch.setattr(
        main,
        "get_dvsa_access_token",
        lambda: "test-access-token",
    )

    monkeypatch.setattr(
        main.requests,
        "get",
        lambda *args, **kwargs: MockDVSAResponse(503),
    )

    response = client.post(
        "/api/v1/vehicles/mot-history",
        json={"registration": "PX24 XRB"},
    )

    assert response.status_code == 503


def test_mot_history_timeout(monkeypatch):
    monkeypatch.setattr(
        main,
        "get_dvsa_access_token",
        lambda: "test-access-token",
    )

    def mock_timeout(*args, **kwargs):
        raise main.requests.exceptions.Timeout()

    monkeypatch.setattr(
        main.requests,
        "get",
        mock_timeout,
    )

    response = client.post(
        "/api/v1/vehicles/mot-history",
        json={"registration": "PX24 XRB"},
    )

    assert response.status_code == 504
