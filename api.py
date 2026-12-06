
from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


# Project paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"

# Load ML models
diabetes_model = joblib.load(MODEL_DIR / "diabetes_model.pkl")

heart_model = joblib.load(MODEL_DIR / "heart_model.pkl")
heart_preprocessor = joblib.load(MODEL_DIR / "heart_preprocessor.pkl")
heart_scaler = joblib.load(MODEL_DIR / "heart_scaler.pkl")

liver_model = joblib.load(MODEL_DIR / "liver_model.pkl")
liver_preprocessor = joblib.load(MODEL_DIR / "liver_preprocessor.pkl")
liver_scaler = joblib.load(MODEL_DIR / "liver_scaler.pkl")

# Diabetes median values
df = pd.read_csv(DATA_DIR / "diabetes.csv")

zero_as_missing = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]

median_values = df[zero_as_missing].replace(0, pd.NA).median()

app = FastAPI(title="MediSense API")


# Response format
def make_result(prediction, probability):
    prediction = int(prediction)
    risk_percentage = round(float(probability) * 100, 2)

    risk_category = (
        "Higher Risk Category"
        if prediction == 1
        else "Lower Risk Category"
    )

    return {
        "prediction": risk_category,
        "risk_percentage": risk_percentage,
        "risk_category": risk_category,
        "disclaimer": (
            "Educational use only. This is a model-generated "
            "screening result, not a medical diagnosis."
        ),
    }


# Health check
@app.get("/health")
def health():
    return {"status": "MediSense API is running"}


# Diabetes request
class DiabetesInput(BaseModel):
    Pregnancies: int
    Glucose: float
    BloodPressure: float
    SkinThickness: float
    Insulin: float
    BMI: float
    DiabetesPedigreeFunction: float
    Age: int


# Heart request
class HeartInput(BaseModel):
    age: int
    sex: str
    cp: str
    trestbps: float
    chol: float
    fbs: bool
    restecg: str
    thalch: float
    exang: bool
    oldpeak: float


# Liver request
class LiverInput(BaseModel):
    Age: int
    Gender: str
    Total_Bilirubin: float
    Direct_Bilirubin: float
    Alkaline_Phosphotase: float
    Alamine_Aminotransferase: float
    Aspartate_Aminotransferase: float
    Total_Protiens: float
    Albumin: float
    Albumin_and_Globulin_Ratio: float


# Diabetes prediction
@app.post("/predict/diabetes")
def predict_diabetes(data: DiabetesInput):
    try:
        input_data = pd.DataFrame([data.model_dump()])

        for column in zero_as_missing:
            if input_data.loc[0, column] == 0:
                input_data.loc[0, column] = median_values[column]

        prediction = diabetes_model.predict(input_data)[0]
        probability = diabetes_model.predict_proba(input_data)[0][1]

        return make_result(prediction, probability)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Heart disease prediction
@app.post("/predict/heart")
def predict_heart(data: HeartInput):
    try:
        heart_input = pd.DataFrame([data.model_dump()])

        encoded = heart_preprocessor.transform(heart_input)
        scaled = heart_scaler.transform(encoded)

        prediction = heart_model.predict(scaled)[0]
        probability = heart_model.predict_proba(scaled)[0][1]

        return make_result(prediction, probability)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Liver disease prediction
@app.post("/predict/liver")
def predict_liver(data: LiverInput):
    try:
        liver_input = pd.DataFrame([data.model_dump()])

        encoded = liver_preprocessor.transform(liver_input)
        scaled = liver_scaler.transform(encoded)

        prediction = liver_model.predict(scaled)[0]
        probability = liver_model.predict_proba(scaled)[0][1]

        return make_result(prediction, probability)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
