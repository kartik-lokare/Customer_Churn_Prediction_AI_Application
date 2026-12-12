"""Smoke tests for the churn API. Run with:  cd backend && pytest -q"""
import pytest
from fastapi.testclient import TestClient

from main import app

HIGH_RISK = {"tenure": 2, "MonthlyCharges": 85.0}
LOW_RISK = {
    "tenure": 60,
    "MonthlyCharges": 60.0,
    "TotalCharges": 3600.0,
    "Contract": "Two year",
    "InternetService": "DSL",
    "PaymentMethod": "Credit card (automatic)",
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # runs startup -> loads model, scaler, columns
        yield c


def test_health(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.json()["model_loaded"] is True


def test_predict_with_only_required_fields(client):
    r = client.post("/predict", json=HIGH_RISK)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["prediction"] in ("Churn", "No Churn")
    assert body["risk_level"] in ("Low", "Medium", "High")
    # defaults were applied
    assert body["inputs_used"]["Contract"] == "Month-to-month"
    assert body["inputs_used"]["TotalCharges"] == 170.0  # tenure x monthly


def test_loyal_customer_is_lower_risk_than_new_customer(client):
    high = client.post("/predict", json=HIGH_RISK).json()["churn_probability"]
    low = client.post("/predict", json=LOW_RISK).json()["churn_probability"]
    assert low < high


def test_missing_required_field_is_rejected(client):
    assert client.post("/predict", json={"tenure": 5}).status_code == 422


def test_invalid_category_is_rejected(client):
    assert client.post("/predict", json={**LOW_RISK, "Contract": "Weekly"}).status_code == 422