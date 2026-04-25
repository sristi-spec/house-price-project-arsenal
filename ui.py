import streamlit as st
import requests
import json
import os
from datetime import datetime

# ---------------- CONFIG ----------------
st.set_page_config(page_title="Arsenal ML System", layout="centered")

st.title("⚔️ Arsenal Auto-Updating ML System")
st.caption("Live model + auto retraining + explanation engine")

model_path = "model.pkl"

# ---------------- SYSTEM STATUS ----------------
st.subheader("📡 System Status")

if os.path.exists(model_path):
    last_update = datetime.fromtimestamp(os.path.getmtime(model_path))
    st.success(f"🟢 Model Active | Last Updated: {last_update}")
else:
    st.error("🔴 Model not found")

# ---------------- LOAD LOG ----------------
def get_log():
    try:
        with open("model_log.json", "r") as f:
            return json.load(f)
    except:
        return None

log = get_log()

st.subheader("⚔️ Update Intelligence")

if log:
    st.write(f"🕒 Time: {log['time']}")
    st.write(f"📉 MSE: {log['mse']:.4f}")
    st.info(f"🧠 Reason: {log['reason']}")
else:
    st.warning("No update logs yet")

st.divider()

# ---------------- INPUT UI ----------------
st.subheader("🏡 Predict House Price")

col1, col2 = st.columns(2)

with col1:
    MedInc = st.number_input("MedInc", value=5.0)
    HouseAge = st.number_input("HouseAge", value=20.0)
    AveRooms = st.number_input("AveRooms", value=6.0)
    AveBedrms = st.number_input("AveBedrms", value=1.0)

with col2:
    Population = st.number_input("Population", value=1000.0)
    AveOccup = st.number_input("AveOccup", value=3.0)
    Latitude = st.number_input("Latitude", value=34.0)
    Longitude = st.number_input("Longitude", value=-118.0)

# ---------------- PREDICTION ----------------
if st.button("🚀 Predict", use_container_width=True):

    response = requests.post(
        "http://127.0.0.1:8000/predict",
        params={
            "MedInc": MedInc,
            "HouseAge": HouseAge,
            "AveRooms": AveRooms,
            "AveBedrms": AveBedrms,
            "Population": Population,
            "AveOccup": AveOccup,
            "Latitude": Latitude,
            "Longitude": Longitude
        }
    )

    result = response.json()

    st.success(f"Prediction: {result['prediction']:.2f}")
    st.info(f"Model Updated: {result['model_last_updated']}")