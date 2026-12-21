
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
