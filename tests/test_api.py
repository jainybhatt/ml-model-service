"""
Basic API tests — run with: python -m pytest tests/ -v
"""
import requests
import pytest
from app.config import settings

BASE_URL = "http://localhost:8000"

@pytest.fixture
def auth_headers():
    return {"X-API-Key": settings.api_key}

def test_health():
    r = requests.get(f"{BASE_URL}/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "healthy"
    assert data["models_loaded"] == 2


def test_list_models():
    r = requests.get(f"{BASE_URL}/models")
    assert r.status_code == 200
    models = r.json()["models"]
    names = [m["name"] for m in models]
    assert "iris-classifier" in names
    assert "housing-regressor" in names


def test_model_not_found():
    r = requests.get(f"{BASE_URL}/models/nonexistent")
    assert r.status_code == 404


def test_predict_iris_valid(auth_headers):
    payload = {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2
    }
   

    r = requests.post(f"{BASE_URL}/predict/iris", json=payload, headers=auth_headers)
    assert r.status_code == 200
    data = r.json()
    assert data["species"] in ["setosa", "versicolor", "virginica"]
    assert "probabilities" in data


def test_predict_iris_invalid(auth_headers):
    payload = {"sepal_length": -1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}
    r = requests.post(f"{BASE_URL}/predict/iris", json=payload, headers=auth_headers)
    assert r.status_code == 422


def test_predict_housing_valid(auth_headers):
    payload = {
        "MedInc": 8.32, "HouseAge": 41.0, "AveRooms": 6.98,
        "AveBedrms": 1.02, "Population": 322.0, "AveOccup": 2.56,
        "Latitude": 37.88, "Longitude": -122.23
    }
    r = requests.post(f"{BASE_URL}/predict/housing", json=payload, headers=auth_headers)
    assert r.status_code == 200
    data = r.json()
    assert "predicted_price" in data
    assert "predicted_price_formatted" in data


def test_predict_housing_bedrooms_gt_rooms(auth_headers):
    payload = {
        "MedInc": 5.0, "HouseAge": 25.0, "AveRooms": 3.0,
        "AveBedrms": 5.0, "Population": 1000.0, "AveOccup": 3.0,
        "Latitude": 37.0, "Longitude": -122.0
    }
    r = requests.post(f"{BASE_URL}/predict/housing", json=payload, headers=auth_headers)
    assert r.status_code == 422


def test_response_time_header():
    r = requests.get(f"{BASE_URL}/health")
    assert "x-process-time-ms" in r.headers