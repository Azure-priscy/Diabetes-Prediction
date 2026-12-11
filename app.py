import streamlit as st
import joblib
import pandas as pd

st.set_page_config(
    page_title="Diabetes Prediction",
    page_icon="🩺",
    layout="centered"
)

@st.cache_resource
def load_model():
    return joblib.load("diabetes_weighted_pipeline.pkl")

model = load_model()

# 1. Initialize all fields to None (empty)
FIELDS = [
    "age", "sex", "bmi", "glucose", "hba1c",
    "systolic", "diastolic", "activity", "family_history", "smoking"
]

for key in FIELDS:
    if key not in st.session_state:
        st.session_state[key] = None

# 2. Reset callback sets everything back to None
def reset_inputs():
    for key in FIELDS:
        st.session_state[key] = None

st.title("Diabetes Prediction System")
st.write("Enter the patient's information below. All fields are required.")

st.header("Patient Information")

# Demographic information
st.subheader("Demographics")
age = st.number_input(
    "Age (years)",
    min_value=1,
    max_value=120,
    step=1,
    placeholder="Enter whole number (1 – 120)",
    key="age"
)
sex = st.selectbox(
    "Sex",
    ["Female", "Male"],
    placeholder="Select sex",
    key="sex"
)

# Clinical measurements
st.subheader("Clinical Measurements")
bmi = st.number_input(
    "BMI (kg/m²)",
    min_value=10.0,
    max_value=80.0,
    step=0.1,
    format="%.1f",
    placeholder="Enter decimal (e.g., 24.5)",
    key="bmi"
)
glucose = st.number_input(
    "Fasting Glucose (mg/dL)",
    min_value=30.0,
    max_value=600.0,
    step=1.0,
    format="%.1f",
    placeholder="Enter number (30.0 – 600.0)",
    key="glucose"
)
hba1c = st.number_input(
    "HbA1c (%)",
    min_value=3.0,
    max_value=20.0,
    step=0.1,
    format="%.1f",
    placeholder="Enter decimal (e.g., 5.7)",
    key="hba1c"
)
systolic = st.number_input(
    "Systolic Blood Pressure (mmHg)",
    min_value=50,
    max_value=260,
    step=1,
    placeholder="Enter whole number (50 – 260)",
    key="systolic"
)
diastolic = st.number_input(
    "Diastolic Blood Pressure (mmHg)",
    min_value=30,
    max_value=160,
    step=1,
    placeholder="Enter whole number (30 – 160)",
    key="diastolic"
)

# Lifestyle and medical history
st.subheader("Lifestyle and Medical History")
activity = st.selectbox(
    "Physical Activity",
    ["Low", "Moderate", "High", "Not specified"],
    placeholder="Select activity level",
    key="activity"
)
family_history = st.selectbox(
    "Family History of Diabetes",
    ["No", "Yes"],
    placeholder="Select Yes or No",
    key="family_history"
)
smoking = st.selectbox(
    "Smoking Status",
    ["Never", "Former", "Current"],
    placeholder="Select smoking status",
    key="smoking"
)

# Action buttons
st.divider()
col1, col2 = st.columns([1, 1])

with col1:
    predict = st.button("Predict", type="primary", use_container_width=True)

with col2:
    st.button("Clear All", on_click=reset_inputs, use_container_width=True)

# Prediction & Validation logic
if predict:
    # Check if any field is still empty (None)
    missing_fields = [key for key in FIELDS if st.session_state[key] is None]

    if missing_fields:
        st.warning("Please fill in all fields before predicting.")
    else:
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

        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]
        positive_probability = probabilities[list(model.classes_).index("Yes")]

        st.subheader("Prediction Result")

        if prediction == "Yes":
            st.error("The model predicts: Diabetes")
        else:
            st.success("The model predicts: No Diabetes")

        st.write(f"Estimated probability of diabetes: **{positive_probability:.2%}**")
