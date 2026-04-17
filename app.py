from __future__ import annotations

import json
import pickle
from pathlib import Path

import pandas as pd
import streamlit as st
from tensorflow.keras.models import load_model


ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "churn_ann_model.keras"
SCALER_PATH = ARTIFACTS_DIR / "scaler.pkl"
FEATURE_COLUMNS_PATH = ARTIFACTS_DIR / "feature_columns.json"


# Page config
st.set_page_config(
    page_title="Customer Churn Prediction Dashboard",
    page_icon="📊",
    layout="wide"
)


# UI Styling
st.markdown(
"""
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1200px;
}

.hero {
    background: linear-gradient(120deg,#3b82f6,#6366f1);
    color:white;
    padding:2rem;
    border-radius:18px;
    text-align:center;
    margin-bottom:2rem;
}

.result-card {
    background:#f8fafc;
    border-radius:14px;
    padding:1.2rem;
    margin-top:1.5rem;
    border-left:6px solid #3b82f6;
}

.stButton>button {
    background: linear-gradient(90deg,#3b82f6,#6366f1);
    color:white;
    border-radius:10px;
    height:3em;
    font-weight:600;
}

.stNumberInput input {
    border-radius:8px;
}

</style>
""",
unsafe_allow_html=True
)


# Header Section
st.markdown(
"""
<div class="hero">
<h1>📊 Customer Churn Prediction Dashboard</h1>
<p>Predict whether a customer will leave the bank using an Artificial Neural Network model</p>
</div>
""",
unsafe_allow_html=True
)


@st.cache_resource
def load_artifacts():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing model file: {MODEL_PATH}. Run model.ipynb first.")

    if not SCALER_PATH.exists():
        raise FileNotFoundError(f"Missing scaler file: {SCALER_PATH}. Run model.ipynb first.")

    if not FEATURE_COLUMNS_PATH.exists():
        raise FileNotFoundError(f"Missing feature columns file: {FEATURE_COLUMNS_PATH}. Run model.ipynb first.")

    model = load_model(MODEL_PATH)

    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)

    with open(FEATURE_COLUMNS_PATH, "r", encoding="utf-8") as f:
        feature_columns = json.load(f)

    return model, scaler, feature_columns


try:
    model, scaler, feature_columns = load_artifacts()
except Exception as error:
    st.error(str(error))
    st.stop()


st.subheader("📥 Enter Customer Details")

with st.form("churn_form"):

    col1, col2 = st.columns(2)

    with col1:

        credit_score = st.number_input("Credit Score", 300, 850, 600)

        gender = st.selectbox("Gender", ["Female", "Male"])

        age = st.number_input("Age", 18, 100, 40)

        tenure = st.number_input("Tenure", 0, 10, 3)

        balance = st.number_input("Balance", 0.0, 250000.0, 60000.0)

    with col2:

        num_products = st.number_input("Products", 1, 4, 2)

        has_cr_card = st.selectbox("Credit Card", ["Yes", "No"])

        is_active_member = st.selectbox("Active Member", ["Yes", "No"])

        estimated_salary = st.number_input("Salary", 0.0, 500000.0, 80000.0)

        geography = st.selectbox("Location", ["France", "Germany", "Spain"])

    submitted = st.form_submit_button("Analyze Risk")


if submitted:

    raw_row = pd.DataFrame(
        [
            {
                "CreditScore": credit_score,
                "Geography": geography,
                "Gender": gender,
                "Age": age,
                "Tenure": tenure,
                "Balance": balance,
                "NumOfProducts": num_products,
                "HasCrCard": 1 if has_cr_card == "Yes" else 0,
                "IsActiveMember": 1 if is_active_member == "Yes" else 0,
                "EstimatedSalary": estimated_salary,
            }
        ]
    )

    processed_row = raw_row.copy()

    processed_row["Gender"] = processed_row["Gender"].map({"Female": 0, "Male": 1})

    processed_row = pd.get_dummies(processed_row, columns=["Geography"], drop_first=True)

    processed_row = processed_row.reindex(columns=feature_columns, fill_value=0)

    scaled_row = scaler.transform(processed_row)

    churn_probability = float(model.predict(scaled_row, verbose=0)[0][0])

    stay_probability = 1.0 - churn_probability

    churn_label = "HIGH RISK" if churn_probability >= 0.5 else "LOW RISK"

    st.markdown('<div class="result-card">', unsafe_allow_html=True)

    st.subheader("Risk Analysis Result")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Churn Risk", f"{churn_probability * 100:.2f}%")

    with col2:
        st.metric("Retention Chance", f"{stay_probability * 100:.2f}%")

    st.write(f"### Final Decision: {churn_label}")

    st.progress(churn_probability)

    if churn_probability >= 0.5:
        st.warning("Customer shows high probability of leaving the bank.")
    else:
        st.success("Customer is likely to stay with the bank.")

    st.markdown("</div>", unsafe_allow_html=True)

    st.caption("Model uses ANN with preprocessing: encoding + scaling")