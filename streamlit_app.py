from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pandas as pd
import streamlit as st

from credit_fraud_ml import get_model_hub
from credit_fraud_ml.data import make_credit_data, make_fraud_data


st.set_page_config(page_title="Credit & Fraud ML Studio", layout="wide")
st.title("Credit & Fraud ML Studio")
st.caption("Python | Scikit-Learn | Streamlit | ML Pipelines")

hub = get_model_hub()
overview = hub.overview()

metric_cols = st.columns(4)
metric_cols[0].metric("Credit ROC-AUC", overview["credit"]["roc_auc"])
metric_cols[1].metric("Credit Recall", overview["credit"]["recall"])
metric_cols[2].metric("Fraud ROC-AUC", overview["fraud"]["roc_auc"])
metric_cols[3].metric("Fraud Recall", overview["fraud"]["recall"])

tab_credit, tab_fraud, tab_monitor = st.tabs(["Credit Risk", "Fraud Detection", "Portfolio Monitor"])

with tab_credit:
    left, right = st.columns([1.1, 0.9])
    with left:
        income = st.number_input("Annual income", 18000, 250000, 76000, step=1000)
        loan = st.number_input("Loan amount", 1000, 100000, 18500, step=500)
        dti = st.slider("Debt-to-income", 0.01, 0.95, 0.31, 0.01)
        history = st.number_input("Credit history months", 1, 420, 92)
        delinq = st.number_input("Delinquencies in 2 years", 0, 10, 0)
        open_accounts = st.number_input("Open accounts", 1, 35, 7)
        employment = st.number_input("Employment years", 0.0, 40.0, 5.4, step=0.1)
        rate = st.number_input("Interest rate", 3.0, 36.0, 12.4, step=0.1)
        home = st.selectbox("Home ownership", ["rent", "mortgage", "own"], index=1)
        purpose = st.selectbox("Purpose", ["debt_consolidation", "small_business", "medical", "education", "home_improvement"])
    credit_payload = {
        "annual_income": income,
        "loan_amount": loan,
        "debt_to_income": dti,
        "credit_history_months": history,
        "delinquencies_2y": delinq,
        "open_accounts": open_accounts,
        "employment_years": employment,
        "interest_rate": rate,
        "home_ownership": home,
        "purpose": purpose,
    }
    with right:
        result = hub.score_credit(credit_payload)
        st.metric("Default risk", f"{result['risk_percent']}%")
        st.info(f"Decision: {result['decision_label']} | Band: {result['risk_band']}")
        st.write("Recommended actions")
        st.write(pd.DataFrame({"action": result["actions"]}))
        st.write("Model signals")
        st.write(pd.DataFrame({"signal": result["signals"]}))

with tab_fraud:
    left, right = st.columns([1.1, 0.9])
    with left:
        amount = st.number_input("Transaction amount", 1.0, 9000.0, 430.0, step=10.0)
        age = st.number_input("Account age days", 1, 3650, 540)
        merchant_risk = st.slider("Merchant risk score", 0.0, 1.0, 0.34, 0.01)
        velocity = st.number_input("Transactions in last hour", 0, 25, 2)
        distance = st.number_input("Distance from home km", 0.0, 9500.0, 18.0, step=5.0)
        device = st.slider("Device trust score", 0.0, 1.0, 0.82, 0.01)
        hour = st.number_input("Hour of day", 0, 23, 14)
        foreign = st.toggle("Foreign transaction", value=False)
        channel = st.selectbox("Channel", ["card_present", "ecommerce", "wallet", "bank_transfer"], index=1)
        category = st.selectbox("Merchant category", ["grocery", "electronics", "travel", "gaming", "fuel", "luxury"], index=1)
    fraud_payload = {
        "transaction_amount": amount,
        "account_age_days": age,
        "merchant_risk_score": merchant_risk,
        "velocity_1h": velocity,
        "distance_from_home_km": distance,
        "device_trust_score": device,
        "hour": hour,
        "is_foreign": int(foreign),
        "channel": channel,
        "merchant_category": category,
    }
    with right:
        result = hub.score_fraud(fraud_payload)
        st.metric("Fraud risk", f"{result['risk_percent']}%")
        st.warning(f"Decision: {result['decision_label']} | Band: {result['risk_band']}")
        st.write("Recommended actions")
        st.write(pd.DataFrame({"action": result["actions"]}))
        st.write("Model signals")
        st.write(pd.DataFrame({"signal": result["signals"]}))

with tab_monitor:
    credit = make_credit_data(600, random_state=101)
    fraud = make_fraud_data(800, random_state=202)
    st.subheader("Batch scoring preview")
    monitor_cols = st.columns(2)
    credit_scores = [hub.score_credit(row.drop(labels=["defaulted"]).to_dict())["probability"] for _, row in credit.head(100).iterrows()]
    fraud_scores = [hub.score_fraud(row.drop(labels=["fraud"]).to_dict())["probability"] for _, row in fraud.head(100).iterrows()]
    monitor_cols[0].line_chart(pd.DataFrame({"credit_default_probability": credit_scores}))
    monitor_cols[1].line_chart(pd.DataFrame({"fraud_probability": fraud_scores}))
    st.dataframe(
        pd.DataFrame(
            {
                "queue": ["credit", "fraud"],
                "records_scored": [100, 100],
                "avg_risk": [round(sum(credit_scores) / len(credit_scores), 4), round(sum(fraud_scores) / len(fraud_scores), 4)],
                "threshold": [overview["credit"]["threshold"], overview["fraud"]["threshold"]],
            }
        ),
        use_container_width=True,
    )
