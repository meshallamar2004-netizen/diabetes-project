import streamlit as st
import numpy as np
import joblib
from keras.models import load_model

model = load_model("diabetes_model.keras")
scaler = joblib.load("scaler.pkl")

st.set_page_config(page_title="Diabetes Prediction", page_icon="🩺")

st.title("🩺 Diabetes Prediction")

Pregnancies = st.number_input("Pregnancies", value=0)
Glucose = st.number_input("Glucose", value=0)
BloodPressure = st.number_input("Blood Pressure", value=0)
SkinThickness = st.number_input("Skin Thickness", value=0)
Insulin = st.number_input("Insulin", value=0)
BMI = st.number_input("BMI", value=0.0)
DiabetesPedigreeFunction = st.number_input("Diabetes Pedigree Function", value=0.0)
Age = st.number_input("Age", value=0)

if st.button("Predict"):

    data = np.array([[Pregnancies,
                      Glucose,
                      BloodPressure,
                      SkinThickness,
                      Insulin,
                      BMI,
                      DiabetesPedigreeFunction,
                      Age]])

    data = scaler.transform(data)

    prediction = model.predict(data)

    if prediction[0][0] > 0.5:
        st.error("⚠️ Diabetic")
    else:
        st.success("✅ Non-Diabetic")
        
