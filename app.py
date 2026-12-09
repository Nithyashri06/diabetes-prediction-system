"""Streamlit interface for the educational diabetes prediction model."""
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path("diabetes_model.pkl")
FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
]

st.set_page_config(page_title="Diabetes Risk Prediction", page_icon="🩺")
st.title("Diabetes Prediction System")
st.caption("Machine Learning project | Random Forest Classifier")

if not MODEL_PATH.exists():
    st.error("Model file not found. First run: python train_model.py")
    st.stop()

model = joblib.load(MODEL_PATH)

st.write("Enter the dataset feature values below:")
with st.form("prediction_form"):
    pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1)
    glucose = st.number_input("Glucose", min_value=0.0, max_value=300.0, value=120.0)
    bp = st.number_input("Blood Pressure", min_value=0.0, max_value=200.0, value=70.0)
    skin = st.number_input("Skin Thickness", min_value=0.0, max_value=100.0, value=20.0)
    insulin = st.number_input("Insulin", min_value=0.0, max_value=900.0, value=80.0)
    bmi = st.number_input("BMI", min_value=0.0, max_value=100.0, value=28.0)
    dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5)
    age = st.number_input("Age", min_value=1, max_value=120, value=30)
    submitted = st.form_submit_button("Predict")

if submitted:
    row = pd.DataFrame([[
        pregnancies, glucose, bp, skin, insulin, bmi, dpf, age
    ]], columns=FEATURES)
    prediction = int(model.predict(row)[0])
    probabilities = model.predict_proba(row)[0]
    st.subheader("Model result")
    if prediction == 1:
        st.warning(f"Model classification: Diabetes class (estimated probability: {probabilities[1]:.1%})")
    else:
        st.success(f"Model classification: No-diabetes class (estimated probability: {probabilities[0]:.1%})")
    st.caption("Educational demonstration only. This result cannot diagnose or rule out diabetes. Consult a qualified healthcare professional for testing and interpretation.")
