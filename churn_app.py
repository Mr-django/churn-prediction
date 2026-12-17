from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

saved = joblib.load(Path(__file__).parent / "model.pkl")

st.title("Customer Churn Prediction")

age = st.number_input("Age", 18, 70, 30)
tenure = st.number_input("Tenure (months)", 1, 72, 5)
contract = st.selectbox("Contract type", ["Month-to-month", "One year", "Two year"])
internet = st.selectbox("Internet service", ["Fiber", "DSL", "No internet"])
monthly = st.number_input("Monthly charges", 20.0, 120.0, 95.0)
total = st.number_input("Total charges", 0.0, 10000.0, 475.0)
calls = st.number_input("Support calls", 0, 20, 4)

if st.button("Predict"):
    new = pd.DataFrame([{
        "age": age, "tenure_months": tenure, "monthly_charges": monthly,
        "total_charges": total, "support_calls": calls,
        "avg_monthly_spend": total / tenure,
        "calls_per_year": calls * 12 / tenure,
        "is_new_customer": int(tenure <= 12),
        f"contract_type_{contract}": 1,
        f"internet_service_{internet}": 1,
    }]).reindex(columns=saved["columns"], fill_value=0)

    prob = saved["model"].predict_proba(new)[0][1]
    st.metric("Churn probability", f"{prob:.1%}")
    if prob >= 0.5:
        st.error("Customer is likely to leave")
    else:
        st.success("Customer is likely to stay")
