from fastapi import FastAPI
import joblib
import os
from datetime import datetime

app = FastAPI()

# ✅ SAFE PATH (fixes your error)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")


def load_model():
    return joblib.load(MODEL_PATH)


def get_model_last_updated():
    timestamp = os.path.getmtime(MODEL_PATH)
    return datetime.fromtimestamp(timestamp)


@app.get("/")
def home():
    return {
        "status": "API running",
        "message": "Auto-updating ML pipeline active"
    }


@app.post("/predict")
def predict(
    MedInc: float,
    HouseAge: float,
    AveRooms: float,
    AveBedrms: float,
    Population: float,
    AveOccup: float,
    Latitude: float,
    Longitude: float
):

    # ✅ Always load latest model
    model = load_model()

    data = [[
        MedInc,
        HouseAge,
        AveRooms,
        AveBedrms,
        Population,
        AveOccup,
        Latitude,
        Longitude
    ]]

    prediction = model.predict(data)

    return {
        "prediction": float(prediction[0]),
        "model_last_updated": str(get_model_last_updated())
    }            
