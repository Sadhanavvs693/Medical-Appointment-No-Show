
import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(
    page_title="Medical Appointment No-Show Prediction & Demand Forecasting",
    page_icon="🏥",
    layout="wide"
)

st.title("🏥 Medical Appointment No-Show Prediction")
st.write("Enter patient details to predict appointment attendance.")

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "models",
    "medical_no_show_model.pkl"
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

st.success("Prediction model loaded successfully!")

st.divider()

st.subheader("1. Patient Information")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Patient Age", min_value=0, max_value=110, value=30)
    gender = st.selectbox("Gender", ["F", "M", "I"])
    specialty = st.selectbox(
        "Medical Specialty",
        ["Unknown", "assist", "enf", "occupational therapy",
         "pedagogo", "physiotherapy", "psychotherapy",
         "sem especialidade", "speech therapy"]
    )

with col2:
    disability = st.selectbox(
        "Disability",
        ["Unknown", "intellectual", "motor"]
    )
    appointment_shift = st.selectbox(
        "Appointment Shift",
        ["morning", "afternoon"]
    )
    patient_needs_companion = st.checkbox("Patient needs a companion")



st.divider()

st.subheader("2. Health Information")

col1, col2 = st.columns(2)

with col1:
    under_12_years_old = int(age < 12)
    over_60_years_old = int(age > 60)

    st.checkbox("Under 12 years old", value=bool(under_12_years_old), disabled=True)
    st.checkbox("Over 60 years old", value=bool(over_60_years_old), disabled=True)

    Hipertension = st.checkbox("Hypertension")
    Diabetes = st.checkbox("Diabetes")

with col2:
    Alcoholism = st.checkbox("Alcoholism")
    Handcap = st.checkbox("Disability / Handicap")
    Scholarship = st.checkbox("Scholarship recipient")



st.divider()

st.subheader("3. Appointment Details")

col1, col2 = st.columns(2)

with col1:
    appointment_time = st.number_input(
        "Appointment Hour",
        min_value=7,
        max_value=18,
        value=10
    )

    appointment_year = st.selectbox("Appointment Year", [2020, 2021])
    appointment_month = st.selectbox("Appointment Month", list(range(1, 13)))

with col2:
    appointment_day = st.number_input(
        "Appointment Day",
        min_value=1,
        max_value=31,
        value=15
    )

    SMS_received = st.checkbox("SMS reminder received")



st.divider()

st.subheader("4. Weather Information")

col1, col2 = st.columns(2)

with col1:
    average_temp_day = st.number_input(
        "Average Temperature (°C)", 8.94, 28.01, 20.60
    )
    max_temp_day = st.number_input(
        "Maximum Temperature (°C)", 13.30, 35.40, 24.00
    )
    average_rain_day = st.number_input(
        "Average Rainfall", 0.0, 4.77, 0.0
    )

with col2:
    max_rain_day = st.number_input(
        "Maximum Rainfall", 0.0, 45.0, 0.2
    )
    rain_intensity = st.selectbox(
        "Rain Intensity", ["heavy", "moderate", "no_rain", "weak"]
    )
    heat_intensity = st.selectbox(
        "Heat Intensity", ["cold", "heavy_cold", "heavy_warm", "mild", "warm"]
    )

rainy_day_before = st.checkbox("It rained on the previous day")



# Automatically calculated features

import datetime

appointment_date = datetime.date(
    appointment_year,
    appointment_month,
    appointment_day
)

appointment_dayofweek = appointment_date.weekday()
is_weekend = int(appointment_dayofweek >= 5)

age_missing = 0
average_temp_day_missing = 0
average_rain_day_missing = 0
max_temp_day_missing = 0
max_rain_day_missing = 0

time_of_day = (
    "Morning" if appointment_time < 12
    else "Afternoon" if appointment_time < 17
    else "Evening"
)

age_group = (
    "Below 12" if age < 12
    else "12-17" if age < 18
    else "60+" if age >= 60
    else "18-59"
)



st.divider()

st.subheader("5. Predict Appointment Attendance")

if st.button("Predict No-Show", type="primary"):

    try:
        input_values = {
            "specialty": specialty,
            "appointment_time": appointment_time,
            "gender": gender,
            "disability": disability,
            "appointment_shift": appointment_shift,
            "age": age,
            "under_12_years_old": under_12_years_old,
            "over_60_years_old": over_60_years_old,
            "patient_needs_companion": int(patient_needs_companion),
            "average_temp_day": average_temp_day,
            "average_rain_day": average_rain_day,
            "max_temp_day": max_temp_day,
            "max_rain_day": max_rain_day,
            "rainy_day_before": int(rainy_day_before),
            "rain_intensity": rain_intensity,
            "heat_intensity": heat_intensity,
            "Hipertension": int(Hipertension),
            "Diabetes": int(Diabetes),
            "Alcoholism": int(Alcoholism),
            "Handcap": int(Handcap),
            "Scholarship": int(Scholarship),
            "SMS_received": int(SMS_received),
            "age_missing": age_missing,
            "average_temp_day_missing": average_temp_day_missing,
            "average_rain_day_missing": average_rain_day_missing,
            "max_temp_day_missing": max_temp_day_missing,
            "max_rain_day_missing": max_rain_day_missing,
            "appointment_year": appointment_year,
            "appointment_month": appointment_month,
            "appointment_day": appointment_day,
            "appointment_dayofweek": appointment_dayofweek,
            "is_weekend": is_weekend,
            "time_of_day": time_of_day,
            "age_group": age_group
        }

        input_df = pd.DataFrame(
            [input_values],
            columns=model.feature_names_in_
        )

        probability = model.predict_proba(input_df)[0][
            list(model.classes_).index(1)
        ]

        threshold = 0.44

        st.divider()
        st.subheader("Prediction Result")

        st.metric(
            "No-Show Probability",
            f"{probability * 100:.2f}%"
        )

        st.progress(float(probability))

        st.caption(
            "The bar represents the model's estimated probability of a no-show."
        )

        if probability >= threshold:
            st.error("Prediction: Patient is likely to MISS the appointment.")
        else:
            st.success("Prediction: Patient is likely to ATTEND the appointment.")

        st.caption("Prediction uses the tuned probability threshold of 0.44.")

        with st.expander("How to interpret this prediction"):
            st.write(
                "The model estimates the probability that a patient may miss "
                "their appointment."
            )
            st.write("A probability of 44% or higher is classified as No-Show.")
            st.write("A probability below 44% is classified as Attendance.")
            st.info(
                "This is a machine-learning estimate, not a guaranteed outcome."
            )

    except ValueError as error:
        st.warning(f"Please check the appointment date: {error}")

