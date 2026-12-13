import streamlit as st
import pandas as pd
import os
import plotly.express as px
import numpy as np

# Page configuration
st.set_page_config(
    page_title="Medical Appointment No-Show Prediction & Demand Forecasting",
    page_icon="🏥",
    layout="wide"
)

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

data_path = os.path.join(
    BASE_DIR,
    "data",
    "Medical_appointment_data_cleaned.csv"
)

forecast_path = os.path.join(
    BASE_DIR,
    "data",
    "final_daily_demand.csv"
)

# Page title
st.title("🏥 Hospital Resource Planning")

st.write(
    "Estimate hospital resource requirements using "
    "historical appointment demand and forecasted demand."
)
# Load datasets

df = pd.read_csv(data_path)

forecast_df = pd.read_csv(forecast_path)

forecast_df["Date"] = pd.to_datetime(forecast_df["Date"])

# Convert appointment date
df["appointment_date_continuous"] = pd.to_datetime(
    df["appointment_date_continuous"]
)

# Calculate daily historical demand
daily_demand = (
    df.groupby("appointment_date_continuous")
    .size()
    .reset_index(name="Appointments")
)

st.success("Historical and forecast data loaded successfully!")
# Demand overview metrics

st.subheader("📊 Demand Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Appointments",
    f"{len(df):,}"
)

col2.metric(
    "Average Historical Demand",
    f"{daily_demand['Appointments'].mean():.2f}"
)

col3.metric(
    "Average Forecast Demand",
    f"{forecast_df['Forecasted_Demand'].mean():.2f}"
)

col4.metric(
    "Peak Historical Demand",
    f"{daily_demand['Appointments'].max():,}"
)
st.subheader("⚙️ Resource Planning Assumptions")

st.info(
    "These are adjustable project assumptions, "
    "not official hospital staffing standards."
)

col1, col2 = st.columns(2)

with col1:
    doctor_capacity = st.number_input(
        "Appointments handled per doctor per day",
        min_value=1,
        max_value=100,
        value=20
    )

with col2:
    staff_capacity = st.number_input(
        "Appointments supported per staff member per day",
        min_value=1,
        max_value=100,
        value=30
    )
    # Calculate resource requirements

st.subheader("👩‍⚕️ Estimated Resource Requirements")

avg_demand = daily_demand["Appointments"].mean()
peak_demand = daily_demand["Appointments"].max()

estimated_doctors = int(np.ceil(avg_demand / doctor_capacity))
estimated_staff = int(np.ceil(avg_demand / staff_capacity))

peak_doctors = int(np.ceil(peak_demand / doctor_capacity))
peak_staff = int(np.ceil(peak_demand / staff_capacity))

col1, col2 = st.columns(2)

col1.metric(
    "Doctors Needed (Average Day)",
    estimated_doctors
)

col2.metric(
    "Support Staff Needed (Average Day)",
    estimated_staff
)

col3, col4 = st.columns(2)

col3.metric(
    "Doctors Needed (Peak Day)",
    peak_doctors
)

col4.metric(
    "Support Staff Needed (Peak Day)",
    peak_staff
)
# Resource comparison chart

resource_data = pd.DataFrame({
    "Resource": ["Doctors", "Support Staff"],
    "Average Day": [estimated_doctors, estimated_staff],
    "Peak Day": [peak_doctors, peak_staff]
})

fig = px.bar(
    resource_data,
    x="Resource",
    y=["Average Day", "Peak Day"],
    barmode="group",
    title="Estimated Resource Requirements: Average vs Peak Day",
    labels={
        "value": "Number of People",
        "variable": "Demand Scenario"
    },
    text_auto=True
)

st.plotly_chart(fig, use_container_width=True)
# Resource planning summary

st.subheader("📝 Resource Planning Summary")

st.write(
    f"Based on average historical demand of {avg_demand:.0f} "
    f"appointments per day, approximately {estimated_doctors} doctors "
    f"and {estimated_staff} support staff may be required "
    f"under the selected assumptions."
)

st.write(
    f"On the highest-demand historical day, with {peak_demand:,} "
    f"appointments, the estimated requirement increases to "
    f"{peak_doctors} doctors and {peak_staff} support staff."
)

st.warning(
    "These estimates are illustrative. Actual staffing depends on "
    "appointment duration, specialty, patient complexity, shift "
    "patterns, staff availability and hospital policies."
)

st.info(
    "Forecast limitation: The demand forecast is an experimental "
    "30-day projection based on historical data ending May 12, 2021. "
    "It should not be treated as a reliable estimate of current "
    "hospital demand or used alone for real-world staffing decisions."
)