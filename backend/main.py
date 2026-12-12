
import json
from contextlib import asynccontextmanager
from typing import Literal, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from tensorflow.keras.models import load_model

MODEL_PATH = "customer_churn_model.keras"
SCALER_PATH = "scaler.pkl"
COLUMNS_PATH = "feature_columns.json"
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
THRESHOLD = 0.5

# Defaults for the optional inputs (the most common value in the dataset)
DEFAULT_CONTRACT = "Month-to-month"
DEFAULT_INTERNET = "Fiber optic"
DEFAULT_PAYMENT = "Electronic check"

artifacts = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    artifacts["model"] = load_model(MODEL_PATH)
    artifacts["scaler"] = joblib.load(SCALER_PATH)
    with open(COLUMNS_PATH) as f:
        artifacts["columns"] = json.load(f)
    yield
    artifacts.clear()


app = FastAPI(title="Customer Churn API", version="2.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


class CustomerInput(BaseModel):
    # compulsory
    tenure: int = Field(..., ge=0, le=120, description="Months with the company (required)")
    MonthlyCharges: float = Field(..., ge=0, description="Monthly bill amount (required)")
    # optional, with defaults
    TotalCharges: Optional[float] = Field(
        None, ge=0, description="Total billed so far. Default: tenure x MonthlyCharges"
    )
    Contract: Literal["Month-to-month", "One year", "Two year"] = DEFAULT_CONTRACT
    InternetService: Literal["DSL", "Fiber optic", "No"] = DEFAULT_INTERNET
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ] = DEFAULT_PAYMENT


class PredictionOutput(BaseModel):
    churn_probability: float
    prediction: Literal["Churn", "No Churn"]
    risk_level: Literal["Low", "Medium", "High"]
    inputs_used: dict


def preprocess(data: CustomerInput):
    total = data.TotalCharges
    if total is None:
        total = data.tenure * data.MonthlyCharges

    row = {c: 0.0 for c in artifacts["columns"]}
    row["tenure"] = float(data.tenure)
    row["MonthlyCharges"] = float(data.MonthlyCharges)
    row["TotalCharges"] = float(total)

    # the first category of each feature was dropped in training -> all zeros
    for col in (
        f"Contract_{data.Contract}",
        f"InternetService_{data.InternetService}",
        f"PaymentMethod_{data.PaymentMethod}",
    ):
        if col in row:
            row[col] = 1.0

    df = pd.DataFrame([row])[artifacts["columns"]]
    df[NUMERIC] = artifacts["scaler"].transform(df[NUMERIC])
    used = {
        "tenure": data.tenure,
        "MonthlyCharges": data.MonthlyCharges,
        "TotalCharges": round(total, 2),
        "Contract": data.Contract,
        "InternetService": data.InternetService,
        "PaymentMethod": data.PaymentMethod,
    }
    return df.values.astype("float32"), used


@app.get("/")
def health():
    return {"status": "ok", "model_loaded": "model" in artifacts}


@app.post("/predict", response_model=PredictionOutput)
def predict(data: CustomerInput):
    try:
        x, used = preprocess(data)
        prob = float(artifacts["model"].predict(x, verbose=0)[0][0])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")

    risk = "Low" if prob < 0.3 else "Medium" if prob < 0.6 else "High"
    return PredictionOutput(
        churn_probability=round(prob, 4),
        prediction="Churn" if prob >= THRESHOLD else "No Churn",
        risk_level=risk,
        inputs_used=used,
    )