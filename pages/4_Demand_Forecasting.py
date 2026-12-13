import streamlit as st
import pandas as pd
import os
import plotly.express as px

# Page configuration
st.set_page_config(
    page_title="Medical Appointment No-Show Prediction & Demand Forecasting",
    page_icon="📈",
    layout="wide"
)

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

comparison_path = os.path.join(
    BASE_DIR, "data", "forecasting_model_comparison.csv"
)

forecast_path = os.path.join(
    BASE_DIR, "data", "final_daily_demand.csv"
)

# Page title
st.title("📈 Demand Forecasting")
st.write(
    "Forecast future appointment demand using historical "
    "appointment patterns and time-series forecasting models."
)
# Load forecasting results

comparison_df = pd.read_csv(comparison_path)
forecast_df = pd.read_csv(forecast_path)

forecast_df["Date"] = pd.to_datetime(forecast_df["Date"])

st.success("Forecasting data loaded successfully!")

# Best performing model
best_model = comparison_df.loc[
    comparison_df["MAE"].idxmin()
]

st.subheader("🏆 Best Performing Forecasting Model")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Selected Model",
    best_model["Model"]
)

col2.metric(
    "MAE",
    round(best_model["MAE"], 2)
)

col3.metric(
    "RMSE",
    round(best_model["RMSE"], 2)
)
# Model comparison chart

st.subheader("📊 Forecasting Model Comparison")

fig = px.bar(
    comparison_df,
    x="Model",
    y="MAE",
    title="MAE Comparison Across Forecasting Models",
    text="MAE"
)

fig.update_layout(
    xaxis_title="Forecasting Model",
    yaxis_title="Mean Absolute Error",
    xaxis_tickangle=-25
)

st.plotly_chart(fig, use_container_width=True)
# 30-Day Demand Forecast

st.subheader("📅 30-Day Appointment Demand Forecast")

fig = px.line(
    forecast_df,
    x="Date",
    y="Forecasted_Demand",
    markers=True,
    title="Predicted Daily Appointment Demand"
)

fig.update_layout(
    xaxis_title="Forecast Date",
    yaxis_title="Predicted Appointments"
)

st.plotly_chart(fig, use_container_width=True)
# Forecast Details Table

st.subheader("📋 Daily Forecast Details")

st.dataframe(
    forecast_df,
    use_container_width=True,
    hide_index=True
)
# Forecasting Explanation

st.subheader("ℹ️ About This Forecast")

st.write("""
- Six forecasting models were evaluated.
- Models were evaluated using chronological training and testing data.
- MAE and RMSE were used to compare forecasting performance.
- The 7-Day Moving Average achieved the lowest MAE and RMSE.
- A 30-day experimental forecast was generated using the selected model.
""")

st.warning(
    "This forecast is based on historical data ending May 12, 2021. "
    "It is an experimental projection, not a prediction of current "
    "hospital demand."
)