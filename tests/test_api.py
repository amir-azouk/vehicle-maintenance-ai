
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
