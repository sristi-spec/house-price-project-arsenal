import time
import pandas as pd
import joblib
import json
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from datetime import datetime
import os

df = pd.read_csv("data.csv")

X = df.drop("price", axis=1)
y = df["price"]

prev_mse = None

while True:
    model = RandomForestRegressor()
    model.fit(X, y)

    preds = model.predict(X)
    mse = mean_squared_error(y, preds)

    joblib.dump(model, "model.pkl")

    # --------- decide reason ----------
    if prev_mse is None:
        reason = "First training"
    elif mse < prev_mse:
        reason = "Model improved (error reduced)"
    else:
        reason = "Model degraded - retrained for safety"

    prev_mse = mse

    # --------- save log for UI ----------
    log = {
        "time": str(datetime.now()),
        "mse": float(mse),
        "reason": reason
    }

    with open("model_log.json", "w") as f:
        json.dump(log, f)

    print("\n======================")
    print("Model Updated ✔", datetime.now())
    print("MSE:", mse)
    print("Reason:", reason)
    print("======================\n")

    time.sleep(60)
