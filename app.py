
import streamlit as st

st.set_page_config(
    page_title="Medical Appointment No-Show Prediction & Demand Forecasting",
    page_icon="🏥",
    layout="wide"
)

st.title("🏥 Medical Appointment No-Show Prediction & Demand Forecasting")
st.subheader("Healthcare Analytics and Demand Forecasting")

st.markdown("""
Welcome to the Medical Appointment Analytics Dashboard.

This project uses machine learning and data analytics
to understand appointment no-shows and explore
healthcare demand patterns.
""")

st.divider()

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Records", "109,557")

with col2:
    st.metric("No-Show Rate", "31.79%")

with col3:
    st.metric("Selected Model", "XGBoost")

st.divider()

st.subheader("Project Modules")

st.markdown("""
- **No-Show Prediction:** Predict whether a patient may miss an appointment.
- **No-Show Analysis:** Explore patterns and trends in missed appointments.
- **Demand Analysis:** Understand appointment demand.
- **Demand Forecasting:** Forecast future appointment demand.
- **Resource Planning:** Explore resource requirements based on demand.
""")

st.info("Use the navigation menu on the left to explore the project.")
