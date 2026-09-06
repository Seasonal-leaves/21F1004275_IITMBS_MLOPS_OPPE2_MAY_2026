from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import pickle
import logging
from datetime import datetime, timezone

app = FastAPI(title="Heart Disease Prediction API")

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

FEATURES = [
    "sno",
    "age",
    "gender",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal"
]

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("heart-api")


class Patient(BaseModel):
    sno: float
    age: float
    gender: float
    cp: float
    trestbps: float
    chol: float
    fbs: float
    restecg: float
    thalach: float
    exang: float
    oldpeak: float
    slope: float
    ca: float
    thal: float


@app.get("/")
def root():
    return {"status": "healthy", "service": "heart-disease-api"}


@app.post("/predict")
def predict(patient: Patient):
    data = patient.model_dump()
    X = pd.DataFrame([data], columns=FEATURES)

    prediction_label = str(model.predict(X)[0])
    prediction = 1 if prediction_label == "yes" else 0

    timestamp = datetime.now(timezone.utc).isoformat()

    logger.info(
        "prediction input=%s output=%s timestamp=%s",
        data,
        prediction,
        timestamp
    )

    return {
        "prediction": prediction,
        "prediction_label": prediction_label,
        "timestamp": timestamp
    }
