"""
FastAPI Inference Application
IIT Kottayam - ML DevOps Lab
Roll No: batch2_2022BCS0101
"""

import pickle
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List

ROLL_NO = "batch2_2022BCS0101"

app = FastAPI(
    title="ML Model Inference API",
    description=f"FastAPI inference service | {ROLL_NO}",
    version="1.0.0",
)

# Load model at startup
model = None

@app.on_event("startup")
def load_model():
    global model
    try:
        with open("model/model.pkl", "rb") as f:
            model = pickle.load(f)
        print(f"[{ROLL_NO}] Model loaded successfully.")
    except FileNotFoundError:
        print(f"[{ROLL_NO}] WARNING: model/model.pkl not found. Train first.")


# --- Request / Response Schemas ---

class PredictRequest(BaseModel):
    features: List[float]  # e.g. [5.1, 3.5, 1.4, 0.2]

class PredictResponse(BaseModel):
    prediction: int
    label: str
    roll_no: str


CLASS_NAMES = {0: "setosa", 1: "versicolor", 2: "virginica"}


# --- Endpoints ---

@app.get("/")
def root():
    return {
        "message": "ML Inference API is running",
        "roll_no": ROLL_NO,
        "batch": "batch2_2022BCS0101",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "roll_no": ROLL_NO,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    if len(request.features) != 4:
        raise HTTPException(
            status_code=400,
            detail="Exactly 4 features required: [sepal_length, sepal_width, petal_length, petal_width]"
        )

    features = np.array(request.features).reshape(1, -1)
    prediction = int(model.predict(features)[0])
    label = CLASS_NAMES.get(prediction, "unknown")

    print(f"[{ROLL_NO}] Prediction: {prediction} ({label}) for input {request.features}")

    return PredictResponse(
        prediction=prediction,
        label=label,
        roll_no=ROLL_NO,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)