# Electric Load Forecasting & Weather Clustering Dashboard

An interactive data intelligence dashboard combining unsupervised clustering and supervised machine learning models to analyze weather patterns and forecast hourly electricity demand across major U.S. cities.

This repository features both an interactive web dashboard (built with Flask) and a desktop interface (built with Tkinter).

---

## Project Objectives

1. **Weather-Energy Clustering**: Groups days/cities based on key meteorological features (`temperature`, `humidity`, `windSpeed`, `pressure`) and electricity `demand` using Principal Component Analysis (PCA) and K-Means clustering.
2. **Electricity Demand Forecasting**: Builds, evaluates, and compares multiple regression and time-series models to predict electricity consumption (in Megawatts).
3. **Interactive Dashboard**: Provides a visual interface where users can select cities, adjust clusters, choose forecasting models, and view model results and horizons in real time.

---

## Technical Stack & Libraries

* **Backend / Web Server**: Flask
* **Desktop GUI**: Tkinter (`tkinter` with Matplotlib integration)
* **Data Manipulation**: `pandas`, `numpy`
* **Machine Learning**: `scikit-learn` (PCA, KMeans, ElasticNet, RandomForest), `xgboost` (XGBoost Regressor)
* **Time-Series Forecasting**: `statsmodels` (ARIMA)
* **Data Visualization**: `matplotlib`, `seaborn`
* **Model Serialization**: `joblib`

---

## Dataset & Features

The dataset merges historical hourly grid electricity demand records (EIA-930 hourly grid monitor) with corresponding hourly localized weather data for ten major U.S. cities:
* **Cities Covered**: Dallas, Houston, Los Angeles (LA), New York City (NYC), Philadelphia, Phoenix, San Antonio, San Diego, San Jose, and Seattle.
* **Target Feature**: `demand` (Electricity load in Megawatts)
* **Meteorological Predictors**:
  * `temperature`: Key driver for heating/cooling loads.
  * `humidity`: Affects the perceived temperature (heat index) and cooling demand.
  * `windSpeed`: Influences building convection and thermal loss.
  * `pressure`: Tracks broader weather fronts and atmospheric changes.

---

## Machine Learning Pipeline

### 1. Unsupervised Clustering (Weather-Energy Profiles)
* **Dimensionality Reduction**: Principal Component Analysis (PCA) reduces the 5-dimensional feature space (`temperature`, `humidity`, `windSpeed`, `pressure`, `demand`) to 2 components.
* **Clustering**: K-Means groups the days/records into $K$ clusters (default: 3).
* **Interpretability**: The dashboard displays the average value of each feature across the generated clusters to explain the meteorological characteristics of each profile.

### 2. Supervised Forecasting Models
The system integrates several predictive models:
* **XGBoost & Random Forest**: Tree-based ensembles that capture non-linear interactions between weather factors (e.g., extreme heat + high humidity spikes).
* **Elastic Net**: A regularized linear regression baseline (L1 and L2 penalties).
* **ARIMA (AutoRegressive Integrated Moving Average)**: A classical univariate time-series model calibrated individually per city, optimized for short-term hourly rolling predictions.

### Model Accuracy Summary

| Model | MAE (Scaled)* | RMSE (Scaled)* | MAPE (%) |
| :--- | :---: | :---: | :---: |
| **XGBoost** | **0.026** | **0.056** | **7.79%** |
| **Random Forest** | **0.026** | **0.058** | **7.98%** |
| **Tuned XGBoost** | 0.029 | 0.057 | 9.91% |
| **Tuned Random Forest** | 0.038 | 0.067 | 14.95% |
| **Elastic Net** | 0.069 | 0.098 | 20.21% |
| **ARIMA (Phoenix)** | 173.004 | 197.155 | 2.80% |

*\*Regression models are evaluated on scaled target values. Predictions are inverse-scaled back to Megawatts for dashboard visualizations.*

---

## Installation & Setup

### Prerequisites
* Python 3.10+
* `pip` (Python package manager)

### 1. Clone & Navigate to Project Directory
```bash
cd "E:\Data Mining Project"
```

### 2. Set Up Virtual Environment (Recommended)
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment (Windows Powershell/Command Prompt)
venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install flask pandas scikit-learn scipy numpy matplotlib seaborn joblib xgboost statsmodels
```

---

## Running the Project

### Option A: Interactive Web Dashboard (Flask)
Start the web application:
```bash
python app.py
```
Open your web browser and navigate to:
```
http://127.0.0.1:5000
```
**Features**:
* Select a city, target start/end date range, forecasting model, and forecast horizon (1–24 hours).
* View PCA cluster scatter plots and feature breakdowns.
* View true vs. predicted electricity demand comparisons.

### Option B: Desktop Interface (Tkinter)
Start the desktop application:
```bash
python front_End.py
```
**Features**:
* Adjust the number of clusters dynamically via a slider.
* Select a city from the dropdown menu.
* Generate and embed PCA cluster plots directly inside a desktop window.
