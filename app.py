
import streamlit as st
import joblib

model = joblib.load("diabetes_weighted_pipeline.pkl")

st.set_page_config(
    page_title="Diabetes Prediction",
    page_icon="🩺",
    layout="centered"
)

st.title("Diabetes Prediction System")
st.write("Enter the patient's information below.")

st.header("Patient Information")

# Demographic information
st.subheader("Demographics")

age = st.number_input("Age", min_value=1, max_value=120, value=30)

sex = st.selectbox(
    "Sex",
    ["Female", "Male"]
)

# Clinical measurements
st.subheader("Clinical Measurements")

bmi = st.number_input("BMI", min_value=0.0, value=25.0)

glucose = st.number_input(
    "Fasting Glucose (mg/dL)",
    min_value=0.0,
    value=100.0
)

hba1c = st.number_input(
    "HbA1c (%)",
    min_value=0.0,
    value=5.5
)

systolic = st.number_input(
    "Systolic Blood Pressure (mmHg)",
    min_value=0,
    value=120
)

diastolic = st.number_input(
    "Diastolic Blood Pressure (mmHg)",
    min_value=0,
    value=80
)

# Lifestyle and medical history
st.subheader("Lifestyle and Medical History")

activity = st.selectbox(
    "Physical Activity",
    ["Low", "Moderate", "High", "Not specified"]
)

family_history = st.selectbox(
    "Family History of Diabetes",
    ["No", "Yes"]
)

smoking = st.selectbox(
    "Smoking Status",
    ["Never", "Former", "Current"]
)

# Prediction button
st.divider()

predict = st.button("Predict", type="primary")

import pandas as pd

if predict:

    input_data = pd.DataFrame([{
        "Age": age,
        "Sex": sex,
        "BMI": bmi,
        "Fasting_Glucose_mg_dL": glucose,
        "HbA1c_Percent": hba1c,
        "Systolic_BP_mmHg": systolic,
        "Diastolic_BP_mmHg": diastolic,
        "Physical_Activity": None if activity == "Not specified" else activity,
        "Family_History": family_history,
        "Smoking_Status": smoking
    }])

    prediction = model.predict(input_data)

    st.write("Prediction:", prediction[0])

    prediction = model.predict(input_data)[0]

    probabilities = model.predict_proba(input_data)[0]

    positive_probability = probabilities[
        list(model.classes_).index("Yes")
    ]

    st.subheader("Prediction Result")

    if prediction == "Yes":
        st.error("The model predicts: Diabetes")
    else:
        st.success("The model predicts: No Diabetes")

    st.write(
        f"Estimated probability of diabetes: "
        f"{positive_probability:.2%}"
    )
