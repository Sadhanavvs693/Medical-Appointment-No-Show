
import streamlit as st
import pandas as pd
import os
import plotly.express as px

st.set_page_config(
    page_title="Medical Appointment No-Show Prediction & Demand Forecasting",
    page_icon="📈",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

comparison_path = os.path.join(DATA_DIR, "forecasting_model_comparison.csv")
forecast_path = os.path.join(DATA_DIR, "final_daily_demand.csv")
rolling_path = os.path.join(DATA_DIR, "forecasting_rolling_model_comparison.csv")
fixed_path = os.path.join(DATA_DIR, "forecasting_fixed_horizon_model_comparison.csv")

st.title("📈 Demand Forecasting")
st.write(
    "Explore the initial demand forecast and additional forecasting "
    "experiments using different evaluation strategies."
)

comparison_df = pd.read_csv(comparison_path)
forecast_df = pd.read_csv(forecast_path)
rolling_df = pd.read_csv(rolling_path)
fixed_df = pd.read_csv(fixed_path)

forecast_df["Date"] = pd.to_datetime(forecast_df["Date"])

st.header("1. Initial Forecasting Experiment")
st.caption(
    "Original daily demand series through May 12, 2021. "
    "These results are retained separately from the additional experiments."
)

best_model = comparison_df.loc[comparison_df["MAE"].idxmin()]

col1, col2, col3 = st.columns(3)
col1.metric("Selected Model", best_model["Model"])
col2.metric("MAE", round(best_model["MAE"], 2))
col3.metric("RMSE", round(best_model["RMSE"], 2))

st.subheader("Initial Model Comparison")

fig = px.bar(
    comparison_df,
    x="Model",
    y="MAE",
    title="MAE Comparison – Initial Experiment",
    text="MAE"
)
fig.update_layout(
    xaxis_title="Forecasting Model",
    yaxis_title="Mean Absolute Error",
    xaxis_tickangle=-25
)
st.plotly_chart(fig, use_container_width=True)

st.subheader("30-Day Appointment Demand Forecast")

fig = px.line(
    forecast_df,
    x="Date",
    y="Forecasted_Demand",
    markers=True,
    title="Original Experimental Daily Demand Forecast"
)
fig.update_layout(
    xaxis_title="Forecast Date",
    yaxis_title="Predicted Appointments"
)
st.plotly_chart(fig, use_container_width=True)

st.subheader("Daily Forecast Details")
st.dataframe(forecast_df, use_container_width=True, hide_index=True)

st.info(
    "The original 30-day forecast covers May 13 to June 11, 2021. "
    "It is an experimental projection based on data ending May 12, 2021, "
    "not a prediction of current hospital demand."
)

st.divider()

st.header("2. Additional Forecasting Research")

st.write(
    "This separate experiment uses daily data from January 1, 2020 to "
    "April 2, 2021, with 366 training days and 92 testing days. "
    "The April 2 cutoff is a provisional analytical choice because the "
    "later part of the original series showed a sharp demand change; "
    "the cause of that change is unknown."
)

st.subheader("Rolling One-Day-Ahead Model Comparison")

st.caption(
    "The actual demand from the previous test day is used as history "
    "when predicting the next day."
)

rolling_sorted = rolling_df.sort_values("MAE").reset_index(drop=True)
best_rolling = rolling_sorted.iloc[0]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Best Rolling Model", best_rolling["Model"])
c2.metric("MAE", f'{best_rolling["MAE"]:.2f}')
c3.metric("WAPE", f'{best_rolling["WAPE_Percent"]:.2f}%')
c4.metric("R²", f'{best_rolling["R2"]:.4f}')

st.dataframe(
    rolling_sorted,
    use_container_width=True,
    hide_index=True,
    column_config={
        "MAPE_Percent": st.column_config.NumberColumn("MAPE (%)", format="%.2f"),
        "WAPE_Percent": st.column_config.NumberColumn("WAPE (%)", format="%.2f"),
        "R2": st.column_config.NumberColumn("R²", format="%.4f")
    }
)

metric_choice = st.selectbox(
    "Choose a metric to compare rolling models",
    ["MAE", "RMSE", "WAPE_Percent", "R2"],
    format_func=lambda value: {
        "MAE": "MAE",
        "RMSE": "RMSE",
        "WAPE_Percent": "WAPE (%)",
        "R2": "R²"
    }[value],
    key="rolling_metric_choice"
)

rolling_chart = px.bar(
    rolling_sorted,
    x="Model",
    y=metric_choice,
    title=f"Rolling Model Comparison – {metric_choice}",
    text=metric_choice
)
rolling_chart.update_layout(xaxis_tickangle=-25)
st.plotly_chart(rolling_chart, use_container_width=True)

st.subheader("Fixed 92-Day Forecast Model Comparison")

st.caption(
    "These classical models forecast the full 92-day test horizon from "
    "the training period. This is a different evaluation strategy from "
    "the rolling one-day-ahead models above."
)

st.dataframe(
    fixed_df,
    use_container_width=True,
    hide_index=True,
    column_config={
        "MAPE_Percent": st.column_config.NumberColumn("MAPE (%)", format="%.2f"),
        "WAPE_Percent": st.column_config.NumberColumn("WAPE (%)", format="%.2f"),
        "R2": st.column_config.NumberColumn("R²", format="%.4f")
    }
)

st.subheader("Research Findings and Limitations")

st.write("**Forecasting targets:** MAPE below 20% and R² above 0.65.")

st.warning(
    f"The best rolling model was {best_rolling['Model']}, with "
    f"MAPE {best_rolling['MAPE_Percent']:.2f}%, "
    f"WAPE {best_rolling['WAPE_Percent']:.2f}%, and "
    f"R² {best_rolling['R2']:.4f}. "
    "The MAPE and R² targets were not achieved."
)

st.write(
    "MAPE can become unstable when actual demand is very low. Four test "
    "days had fewer than 10 appointments. WAPE is a more stable aggregate "
    "percentage metric in this situation, but its value is also high. "
    "Daily demand volatility and sharp spikes remain important limitations."
)

st.warning(
    "The additional experiment excludes dates after April 2, 2021. "
    "This cutoff is provisional, and the cause of the later demand change "
    "has not been established. Forecasts are experimental and should not "
    "be used as operational predictions."
)
