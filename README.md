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

Six forecasting approaches were evaluated using chronological training and testing data.

The dataset was divided into:

- Training records: 398
- Testing records: 100

### Forecasting Model Comparison

| Forecasting Model | MAE | RMSE |
|---|---:|---:|
| Naive Forecast | 200.31 | 337.74 |
| 7-Day Moving Average | 166.17 | 260.93 |
| Simple Exponential Smoothing | 240.76 | 286.71 |
| Holt's Linear Trend | 261.08 | 300.24 |
| Holt-Winters | 253.20 | 313.20 |
| ARIMA (1,1,1) | 239.39 | 286.85 |

**Best-performing model: 7-Day Moving Average**

It achieved the lowest MAE and RMSE among the evaluated forecasting models.

### Forecast Limitation

The 30-day forecast covers May 13 to June 11, 2021.

It is an experimental projection based on historical data ending May 12, 2021. Due to the sharp decline in appointment demand near the end of the dataset, this forecast should not be interpreted as a reliable estimate of current hospital demand.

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
│   └── forecasting_model_comparison.csv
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
git clone <YOUR_GITHUB_REPOSITORY_URL>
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