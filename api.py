# api.py ──────────────────────────────────────────────────────────────
import joblib
import json
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Fraud Detection API")

# ── LOAD MODEL, SCALER, AND THRESHOLD AT STARTUP ─────────────────────
model = joblib.load("models/fraud_model.pkl")
scaler = joblib.load("models/scaler.pkl")

with open("models/threshold.json") as f:
    THRESHOLD = json.load(f)["threshold"]

print(f"Model loaded. Decision threshold: {THRESHOLD}")

# exact column order the scaler was trained on — order matters!
FEATURE_COLS = [
    'income', 'name_email_similarity', 'prev_address_months_count',
    'current_address_months_count', 'customer_age', 'days_since_request',
    'intended_balcon_amount', 'zip_count_4w', 'velocity_6h', 'velocity_24h',
    'velocity_4w', 'bank_branch_count_8w', 'date_of_birth_distinct_emails_4w',
    'credit_risk_score', 'email_is_free', 'phone_home_valid', 'phone_mobile_valid',
    'bank_months_count', 'has_other_cards', 'proposed_credit_limit',
    'foreign_request', 'session_length_in_minutes', 'keep_alive_session',
    'device_distinct_emails_8w', 'month', 'payment_type_AB', 'payment_type_AC',
    'payment_type_AD', 'payment_type_AE', 'employment_status_CB',
    'employment_status_CC', 'employment_status_CD', 'employment_status_CE',
    'employment_status_CF', 'employment_status_CG', 'housing_status_BB',
    'housing_status_BC', 'housing_status_BD', 'housing_status_BE',
    'housing_status_BF', 'housing_status_BG', 'source_TELEAPP',
    'device_os_macintosh', 'device_os_other', 'device_os_windows', 'device_os_x11'
]

# ── DEFINE WHAT A TRANSACTION LOOKS LIKE ─────────────────────────────
class Transaction(BaseModel):
    income: float = 0.5
    name_email_similarity: float = 0.5
    prev_address_months_count: int = 12
    current_address_months_count: int = 12
    customer_age: int = 30
    days_since_request: float = 1.0
    intended_balcon_amount: float = 0.0
    zip_count_4w: int = 10
    velocity_6h: float = 4000.0
    velocity_24h: float = 4000.0
    velocity_4w: float = 4000.0
    bank_branch_count_8w: int = 1
    date_of_birth_distinct_emails_4w: int = 0
    credit_risk_score: float = 100.0
    email_is_free: int = 0
    phone_home_valid: int = 1
    phone_mobile_valid: int = 1
    bank_months_count: int = 12
    has_other_cards: int = 0
    proposed_credit_limit: float = 500.0
    foreign_request: int = 0
    session_length_in_minutes: float = 5.0
    keep_alive_session: int = 1
    device_distinct_emails_8w: int = 1
    month: int = 1
    payment_type_AB: int = 0
    payment_type_AC: int = 0
    payment_type_AD: int = 0
    payment_type_AE: int = 0
    employment_status_CB: int = 0
    employment_status_CC: int = 0
    employment_status_CD: int = 0
    employment_status_CE: int = 0
    employment_status_CF: int = 0
    employment_status_CG: int = 0
    housing_status_BB: int = 0
    housing_status_BC: int = 0
    housing_status_BD: int = 0
    housing_status_BE: int = 0
    housing_status_BF: int = 0
    housing_status_BG: int = 0
    source_TELEAPP: int = 0
    device_os_macintosh: int = 0
    device_os_other: int = 0
    device_os_windows: int = 0
    device_os_x11: int = 0

# ── RESPONSE FORMAT ───────────────────────────────────────────────────
class PredictionResponse(BaseModel):
    fraud_probability: float
    is_fraud: bool
    risk_tier: str
    threshold_used: float

def get_risk_tier(prob: float) -> str:
    if prob < 0.1:
        return "LOW"
    elif prob < 0.3:
        return "MEDIUM"
    return "HIGH"

# ── PREDICTION ENDPOINT ───────────────────────────────────────────────
@app.post("/predict", response_model=PredictionResponse)
def predict(txn: Transaction):
    # convert to dataframe in exact column order scaler expects
    input_df = pd.DataFrame([txn.dict()])[FEATURE_COLS]
    input_scaled = scaler.transform(input_df)
    fraud_prob = float(model.predict_proba(input_scaled)[0][1])
    is_fraud = fraud_prob >= THRESHOLD

    return PredictionResponse(
        fraud_probability=round(fraud_prob, 4),
        is_fraud=is_fraud,
        risk_tier=get_risk_tier(fraud_prob),
        threshold_used=THRESHOLD
    )

# ── HEALTH CHECK ──────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "threshold": THRESHOLD}

# run with: uvicorn api:app --reload