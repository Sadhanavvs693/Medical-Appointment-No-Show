# Medical Appointment No-Show Prediction & Demand Forecasting

## 1. Project Overview

This project focuses on predicting patient appointment no-shows and analysing hospital appointment demand using Machine Learning and Time Series Forecasting.

It combines predictive analytics, historical demand analysis, experimental forecasting, and resource planning in an interactive Streamlit dashboard.

The objective is to help understand patient attendance patterns, identify potential no-shows, analyse appointment demand, and estimate resource requirements.

## 2. Project Objectives

- Analyse patient appointment attendance patterns.
- Identify factors associated with missed appointments.
- Predict the probability of a patient missing an appointment.
- Analyse daily, monthly, and weekly appointment demand.
- Compare multiple time series forecasting techniques.
- Estimate hospital resource requirements using adjustable assumptions.
- Present analytical results through an interactive dashboard.

## 3. Dataset Overview

The project uses a medical appointment dataset containing patient and appointment-related information.

| Description | Details |
|---|---:|
| Original records | 109,593 |
| Duplicate records removed | 36 |
| Final cleaned records | 109,557 |
| Original features | 26 |
| Cleaned features | 36 |
| Appointment period | January 2020 – May 2021 |
| No-show rate | 31.79% |

The dataset includes information such as:

- Patient age and gender
- Medical conditions and disabilities
- Appointment date and time
- Medical specialty
- SMS reminders
- Weather-related information
- Patient attendance status

## 4. Data Preprocessing

The following preprocessing activities were performed:

- Checked and handled missing values.
- Identified and removed duplicate records.
- Handled missing numerical and categorical information.
- Created appointment-related date features.
- Extracted appointment year, month, day, and weekday.
- Created age groups and appointment time features.
- Prepared categorical and numerical variables for machine learning.

## 5. No-Show Prediction

### Machine Learning Model

**Final Model: Tuned XGBoost Classifier**

The classification pipeline includes preprocessing and the trained prediction model.

The target variable represents whether a patient attended or missed an appointment.

- No = 0 (Attended)
- Yes = 1 (No-show)

A tuned probability threshold of **0.44** was selected to improve no-show detection.

### Final Test Results

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 68.28% |
| Precision | 50.08% |
| Recall | 76.64% |
| F1 Score | 60.57% |
| ROC-AUC | 0.7586 |

Recall is particularly important because the model aims to identify patients who may miss their appointments.

## 6. Demand Analysis

Historical appointment demand was analysed to understand hospital activity patterns.

The analysis includes:

- Daily appointment demand trends.
- Monthly appointment demand.
- Appointment demand by weekday.
- Peak-demand days.
- Low-demand days.
- Average and maximum daily demand.

### Demand Overview

| Metric | Result |
|---|---:|
| Total appointments | 109,557 |
| Unique appointment days | 498 |
| Average daily demand | 219.99 |
| Maximum daily demand | 1,510 |

## 7. Demand Forecasting

### 7.1 Initial Demand Forecasting Experiment (Original Dataset Period)

The initial experiment used the original daily demand series covering the full available appointment period through May 12, 2021. Six forecasting approaches were evaluated using a chronological split.

- Training records: 398
- Testing records: 100

| Forecasting Model | MAE | RMSE |
|---|---:|---:|
| Naive Forecast | 200.31 | 337.74 |
| 7-Day Moving Average | 166.17 | 260.93 |
| Simple Exponential Smoothing | 240.76 | 286.71 |
| Holt's Linear Trend | 261.08 | 300.24 |
| Holt-Winters | 253.20 | 313.20 |
| ARIMA (1,1,1) | 239.39 | 286.85 |

**Best model in this initial experiment: 7-Day Moving Average.** It achieved the lowest MAE and RMSE among these six models.

The original 30-day forecast covers May 13 to June 11, 2021. It is an experimental projection based on historical data ending May 12, 2021, and should not be interpreted as a reliable estimate of current hospital demand.

### 7.2 Additional Forecasting Research (January 2020 – April 2, 2021)

A separate experiment was conducted using data from January 1, 2020 to April 2, 2021. Records after April 2, 2021 were excluded for this experiment because the later part of the original series showed a sharp change in demand. The reason for that change has not been established; therefore, the cutoff is an analytical choice, not a confirmed explanation of the underlying data.

After filtering and removing exact duplicate records, the updated daily series contained **458 calendar days**, with no missing dates.

A chronological split was used:

| Dataset | Days | Period |
|---|---:|---|
| Training | 366 | January 1 – December 31, 2020 |
| Testing | 92 | January 1 – April 2, 2021 |

#### Feature Engineering

For the machine learning regression experiments, the following predictors were created:

- Calendar features: day of week, month, and weekend indicator.
- Lag features: demand from 1, 7, and 14 days earlier.
- Rolling features: previous 7-day and 14-day average demand.

After creating lag and rolling features and removing rows without sufficient history, the feature dataset contained 444 rows. The resulting training and testing sets contained 352 and 92 rows, respectively.

#### Rolling One-Day-Ahead Model Comparison

The machine learning models were evaluated using a **rolling one-day-ahead** strategy. As the test period progresses, the actual demand from the previous day is available as historical input for the next day's prediction.

| Model | MAE | RMSE | MAPE | WAPE | R² |
|---|---:|---:|---:|---:|---:|
| 7-Day Moving Average | 192.01 | 247.44 | 570.24% | 62.84% | 0.1276 |
| Seasonal Naive | 179.49 | 275.20 | 102.10% | 58.74% | -0.0791 |
| XGBoost Regressor | 153.77 | 240.73 | 368.85% | 50.32% | 0.1743 |
| **Random Forest Regressor** | **150.79** | **234.25** | **297.73%** | **49.35%** | **0.2181** |
| CatBoost Regressor | 157.43 | 242.60 | 439.31% | 51.52% | 0.1614 |
| LightGBM Regressor | 159.99 | 246.64 | 468.22% | 52.36% | 0.1332 |

**Best model among the rolling models tested: Random Forest Regressor**, based on the lowest MAE and RMSE and the highest R² in this comparison. Its performance was only modestly better than XGBoost.

#### Fixed 92-Day Forecast Model Comparison

Classical forecasting models were also evaluated by generating a fixed 92-day forecast from the training period. These results use a different forecasting protocol from the rolling one-day-ahead machine learning experiment and **should not be ranked directly against the rolling models above**.

| Model | MAE | RMSE | MAPE | WAPE | R² |
|---|---:|---:|---:|---:|---:|
| Holt-Winters | 253.05 | 351.66 | 241.51% | 82.81% | -0.7621 |
| ARIMA (1,1,1) | 256.12 | 358.26 | 174.69% | 83.82% | -0.8289 |
| SARIMA (1,1,1)(1,1,1,7) | 248.27 | 345.50 | 216.26% | 81.25% | -0.7009 |
| Prophet | 247.45 | 343.87 | 221.80% | 80.98% | -0.6849 |

#### Forecasting Targets and Findings

The forecasting research targets were:

- MAPE below 20%.
- R² above 0.65.

The best rolling model, Random Forest, recorded **MAPE of 297.73%** and **R² of 0.2181**. Therefore, **neither forecasting target was achieved**. Its WAPE was 49.35%, which also indicates substantial aggregate prediction error.

MAPE is particularly sensitive when actual daily demand is very small. In the 92-day test period, four days had fewer than 10 appointments. WAPE provides a more stable aggregate percentage error in this situation, but the observed WAPE also remains high. The test period additionally contains substantial variation and sharp demand spikes, which make accurate forecasting difficult.

The original experiment and this additional research use different data periods and evaluation setups. Their results are documented separately to avoid mixing incomparable results.

## 8. Hospital Resource Planning

The Resource Planning module uses historical appointment demand to estimate potential staffing requirements.

Users can adjust the following assumptions:

- Appointments handled per doctor per day.
- Appointments supported per staff member per day.

The dashboard calculates estimated staffing requirements for average and peak historical demand.

### Example Using Default Assumptions

| Resource | Average Day | Peak Day |
|---|---:|---:|
| Doctors | 11 | 76 |
| Support Staff | 8 | 51 |

These are illustrative estimates, not official hospital staffing standards. Actual requirements depend on appointment duration, medical specialty, patient complexity, shifts, staff availability, and hospital policies.

## 9. Streamlit Dashboard

The project includes six interactive pages:

1. **Home** – Project introduction and navigation.
2. **No-Show Prediction** – Predicts the probability of a patient missing an appointment.
3. **No-Show Analysis** – Visualises attendance patterns and no-show trends.
4. **Demand Analysis** – Explores historical appointment demand.
5. **Demand Forecasting** – Compares forecasting models and displays experimental forecasts.
6. **Resource Planning** – Estimates staffing requirements using adjustable assumptions.

## 10. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- CatBoost
- LightGBM
- Prophet
- Statsmodels
- SciPy
- Matplotlib
- Seaborn
- Plotly
- Streamlit
- Joblib
- Jupyter Notebook

## 11. Project Structure

```text
Medical-Appointment-No-Show/
│
├── app.py
│
├── pages/
│   ├── 1_No_Show_Prediction.py
│   ├── 2_No_Show_Analysis.py
│   ├── 3_Demand_Analysis.py
│   ├── 4_Demand_Forecasting.py
│   └── 5_Resource_Planning.py
│
├── data/
│   ├── Medical_appointment_data.csv
│   ├── Medical_appointment_data_cleaned.csv
│   ├── final_daily_demand.csv
│   ├── forecasting_model_comparison.csv
│   ├── forecasting_rolling_model_comparison.csv
│   └── forecasting_fixed_horizon_model_comparison.csv
│
├── models/
│   └── medical_no_show_model.pkl
│
├── notebooks/
│   └── Medical_Appointment_No_Show.ipynb
│
├── requirements.txt
│
└── README.md
```

## 12. Installation and Execution

### Step 1: Clone the repository

```bash
git clone https://github.com/Sadhanavvs693/Medical-Appointment-No-Show.git
```

### Step 2: Navigate to the project directory

```bash
cd Medical-Appointment-No-Show
```

### Step 3: Create a virtual environment

```bash
python -m venv venv
```

### Step 4: Activate the environment

Windows:

```bash
venv\Scripts\activate
```

### Step 5: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Streamlit application

```bash
python -m streamlit run app.py
```

The dashboard will open in your default web browser.

## 13. Key Learnings

- Data cleaning and preprocessing.
- Exploratory Data Analysis.
- Classification model development and evaluation.
- Probability threshold tuning.
- Time series forecasting and model comparison.
- Interactive dashboard development using Streamlit.
- Translating analytical results into resource planning estimates.

## 14. Limitations

- The prediction model is based on historical appointment data and may not generalise to every hospital.
- Forecasting results are affected by the sharp demand decline near the end of the available dataset.
- Resource estimates use simplified appointment-capacity assumptions.
- The project is intended for analytical and educational purposes, not direct clinical or operational decision-making.

## 15. Conclusion

This project demonstrates an end-to-end data science workflow combining machine learning, exploratory data analysis, time series forecasting, and interactive dashboard development.

It provides an integrated view of patient no-show prediction, historical appointment demand, experimental forecasting, and illustrative hospital resource planning.

**Project Title:** Medical Appointment No-Show Prediction & Demand Forecasting
