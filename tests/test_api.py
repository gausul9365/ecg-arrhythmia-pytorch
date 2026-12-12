
import json
import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_loaded"] is True


def test_valid_prediction(client):
    signal = np.random.default_rng(42).normal(
        size=360
    ).tolist()

    response = client.post(
        "/predict",
        json={"signal": signal}
    )

    assert response.status_code == 200

    result = response.json()

    assert result["predicted_class"] in ["N", "S", "V", "F", "Q"]
    assert result["predicted_class_id"] in range(5)

    probabilities = result["calibrated_probabilities"]

    assert set(probabilities.keys()) == {"N", "S", "V", "F", "Q"}
    assert all(0 <= p <= 1 for p in probabilities.values())
    assert sum(probabilities.values()) == pytest.approx(1.0, abs=1e-5)

    assert len(result["gradcam"]) == 360
    assert np.isfinite(result["gradcam"]).all()

    assert result["inference_time_ms"] >= 0


def test_invalid_signal_length(client):
    response = client.post(
        "/predict",
        json={"signal": [0.5] * 100}
    )

    assert response.status_code == 422





def test_nan_signal_rejected(client):
    signal = [0.5] * 360
    signal[10] = float("nan")

    response = client.post(
        "/predict",
        content=json.dumps(
            {"signal": signal},
            allow_nan=True
        ),
        headers={"Content-Type": "application/json"}
    )

    assert response.status_code == 422


def test_infinite_signal_rejected(client):
    signal = [0.5] * 360
    signal[10] = float("inf")

    response = client.post(
        "/predict",
        content=json.dumps(
            {"signal": signal},
            allow_nan=True
        ),
        headers={"Content-Type": "application/json"}
    )

    assert response.status_code == 422
