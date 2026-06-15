from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "diabetes_model.pkl"

DEFAULT_VALUES = {
    "SkinThickness": 29,
    "Insulin": 125,
    "DiabetesPedigreeFunction": 0.373,
}

st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon="D",
    layout="centered",
)

st.title("Diabetes Prediction System")
st.write("Enter the important patient details below and click Predict.")

if not MODEL_PATH.exists():
    st.error("Model file not found. Please run train.py first.")
    st.stop()

model = joblib.load(MODEL_PATH)

col1, col2 = st.columns(2)

with col1:
    glucose = st.number_input("Glucose Level", min_value=0, value=117)
    bmi = st.number_input("BMI", min_value=0.0, value=32.3, format="%.1f")
    age = st.number_input("Age", min_value=1, value=29)

with col2:
    blood_pressure = st.number_input("Blood Pressure", min_value=0, value=72)
    pregnancies = st.number_input("Pregnancies", min_value=0, value=3, step=1)

if st.button("Predict"):
    input_data = pd.DataFrame([{
        **DEFAULT_VALUES,
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": blood_pressure,
        "BMI": bmi,
        "Age": age,
    }])

    input_data = input_data[[
        "Pregnancies",
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
        "DiabetesPedigreeFunction",
        "Age",
    ]]

    prediction = model.predict(input_data)[0]

    if prediction == 1:
        st.error("The model predicts that the patient may have diabetes.")
    else:
        st.success("The model predicts that the patient may not have diabetes.")
