from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import pickle

# -------------------------
# Load Model
# -------------------------
with open("random_forest_model.pkl", "rb") as f:
    model = pickle.load(f)

# -------------------------
# Feature Order (IMPORTANT)
# -------------------------
FEATURE_NAMES = [
    "Unnamed_0","Store","Dept","IsHoliday","Temperature","Fuel_Price",
    "MarkDown1","MarkDown2","MarkDown3","MarkDown4","MarkDown5",
    "CPI","Unemployment","Type","Size",
    "Year","Month","Week","Day","DayOfWeek","Quarter",
    "Lag_1","Lag_2","Lag_7","Rolling_3","Rolling_7"
]

# -------------------------
# FastAPI App
# -------------------------
app = FastAPI(
    title="Sales Prediction API",
    description="Predict Weekly Sales using Random Forest model",
    version="1.0"
)

# -------------------------
# Request Schema
# -------------------------
class SalesInput(BaseModel):
    features: list

# -------------------------
# API Routes
# -------------------------

@app.get("/")
def home():
    return {
        "message": "Sales Prediction API is running!",
        "required_feature_count": len(FEATURE_NAMES),
        "feature_order": FEATURE_NAMES
    }

@app.post("/predict")
def predict_sales(data: SalesInput):
    # Validate input size
    if len(data.features) != len(FEATURE_NAMES):
        return {
            "error": f"Expected {len(FEATURE_NAMES)} features, but got {len(data.features)}"
        }

    # Convert to array
    arr = np.array(data.features).reshape(1, -1)

    # Make prediction
    prediction = model.predict(arr)[0]

    return {
        "prediction": float(prediction),
        "note": "Weekly Sales prediction"
    }
