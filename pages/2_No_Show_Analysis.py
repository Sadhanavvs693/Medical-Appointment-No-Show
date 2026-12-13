import streamlit as st
import pandas as pd
import os

st.set_page_config(
    page_title="Medical Appointment No-Show Prediction & Demand Forecasting",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Medical Appointment No-Show Analysis")

st.write(
    "Explore appointment attendance patterns and understand "
    "factors associated with missed appointments."
)

DATA_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "data",
    "Medical_appointment_data_cleaned.csv"
)

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

df = load_data()

st.success("Dataset loaded successfully!")

st.write("Dataset shape:", df.shape)

# Key Performance Metrics
total_appointments = len(df)
show_count = (df["no_show"].str.lower() == "no").sum()
no_show_count = (df["no_show"].str.lower() == "yes").sum()
no_show_rate = (no_show_count / total_appointments) * 100

st.subheader("Appointment Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Appointments", f"{total_appointments:,}")
col2.metric("Show Count", f"{show_count:,}")
col3.metric("No-Show Count", f"{no_show_count:,}")
col4.metric("No-Show Rate", f"{no_show_rate:.2f}%")

# Show vs No-Show Distribution
st.subheader("Show vs No-Show Distribution")

attendance_counts = pd.Series({
    "Show": show_count,
    "No-Show": no_show_count
})

st.pyplot(
    attendance_counts.plot(
        kind="pie",
        autopct="%1.1f%%",
        figsize=(6, 6),
        ylabel="",
        title="Appointment Attendance Distribution"
    ).figure
)


# No-Show Rate by Age Group
st.subheader("No-Show Rate by Age Group")

age_analysis = df.groupby("age_group")["no_show"].apply(
    lambda x: (x.str.lower() == "yes").mean() * 100
).reindex(["Below 12", "12-17", "18-59", "60+"])

st.bar_chart(age_analysis)


# No-Show Rate by Appointment Month
st.subheader("No-Show Rate by Appointment Month")

monthly_analysis = df.groupby("appointment_month")["no_show"].apply(
    lambda x: (x.str.lower() == "yes").mean() * 100
).reindex(range(1, 13))

st.bar_chart(monthly_analysis)


# No-Show Rate by Weekday
st.subheader("No-Show Rate by Day of the Week")

weekday_names = {
    0: "Monday",
    1: "Tuesday",
    2: "Wednesday",
    3: "Thursday",
    4: "Friday",
    5: "Saturday",
    6: "Sunday"
}

weekday_analysis = df.groupby("appointment_dayofweek")["no_show"].apply(
    lambda x: (x.str.lower() == "yes").mean() * 100
)

weekday_analysis.index = weekday_analysis.index.map(weekday_names)

st.bar_chart(weekday_analysis)


# No-Show Rate by SMS Received
st.subheader("No-Show Rate by SMS Reminder")

sms_analysis = df.groupby("SMS_received")["no_show"].apply(
    lambda x: (x.str.lower() == "yes").mean() * 100
)

sms_analysis.index = ["SMS Not Received", "SMS Received"]

st.bar_chart(sms_analysis)


# No-Show Rate by Appointment Shift
st.subheader("No-Show Rate by Appointment Shift")

shift_analysis = df.groupby("appointment_shift")["no_show"].apply(
    lambda x: (x.str.lower() == "yes").mean() * 100
).reindex(["morning", "afternoon"])

shift_analysis.index = ["Morning", "Afternoon"]

st.bar_chart(shift_analysis)
