import streamlit as st
import pandas as pd
import os

st.set_page_config(
    page_title="Medical Appointment No-Show Prediction & Demand Forecasting",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Medical Appointment Demand Analysis")

st.write(
    "Explore daily, monthly and weekday appointment demand "
    "to understand healthcare service utilization."
)

DATA_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "data",
    "Medical_appointment_data_cleaned.csv"
)

@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)
    data["appointment_date_continuous"] = pd.to_datetime(
        data["appointment_date_continuous"]
    )
    return data

df = load_data()

st.success("Appointment dataset loaded successfully!")


# Daily Demand Calculation
daily_demand = df.groupby(
    "appointment_date_continuous"
).size().sort_index()

# Demand Overview Metrics
total_appointments = len(df)
total_days = daily_demand.count()
average_daily_demand = daily_demand.mean()
maximum_daily_demand = daily_demand.max()

st.subheader("Daily Demand Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Appointments", f"{total_appointments:,}")
col2.metric("Appointment Days", f"{total_days:,}")
col3.metric("Average Daily Demand", f"{average_daily_demand:.2f}")
col4.metric("Maximum Daily Demand", f"{maximum_daily_demand:,}")


# Daily Appointment Demand Trend
st.subheader("Daily Appointment Demand Trend")

st.line_chart(daily_demand)


# Monthly Appointment Demand
st.subheader("Monthly Appointment Demand")

monthly_demand = df.groupby(
    ["appointment_year", "appointment_month"]
).size()

monthly_demand.index = [
    f"{year}-{month:02d}"
    for year, month in monthly_demand.index
]

st.bar_chart(monthly_demand)


# Weekday Appointment Demand
st.subheader("Appointment Demand by Weekday")

weekday_names = {
    0: "Monday",
    1: "Tuesday",
    2: "Wednesday",
    3: "Thursday",
    4: "Friday",
    5: "Saturday",
    6: "Sunday"
}

weekday_demand = df.groupby(
    "appointment_dayofweek"
).size().reindex(range(7))

weekday_demand.index = weekday_demand.index.map(weekday_names)

st.bar_chart(weekday_demand)


# Peak and Low Demand Analysis
st.subheader("Peak-Demand Days")

peak_days = daily_demand.nlargest(5).reset_index()
peak_days.columns = ["Appointment Date", "Appointment Count"]

st.dataframe(peak_days, use_container_width=True)

st.subheader("Low-Demand Days")

low_days = daily_demand.nsmallest(5).reset_index()
low_days.columns = ["Appointment Date", "Appointment Count"]

st.dataframe(low_days, use_container_width=True)
