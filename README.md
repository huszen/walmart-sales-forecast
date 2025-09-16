# 🛒 Walmart Sales Forecasting

This project explores **sales forecasting** using both traditional machine learning and deep learning models.  
The dataset is based on **Walmart weekly sales** data (`features.csv`, `stores.csv`, `train.csv`, `test.csv`).

---

## 🛢Data 
   - `https://www.kaggle.com/datasets/aslanahmedov/walmart-sales-forecast`
---

## 📂 Project Overview

The goal is to predict weekly sales for different Walmart stores and departments using historical data, calendar features, and engineered time-series features (lags & rolling means).

We experimented with multiple approaches:

1. **Model 1 (Calendar Features Only)**

   - Features: `Year`, `Month`, `WeekOfYear`, `IsHoliday`
   - Model: Linear Regression

2. **Model 2 (Calendar + Lags)**

   - Features: Calendar features + `lag_1`, `lag_2`, `lag_3`, `lag_52`, and `roll_mean_4`
   - Model: Linear Regression

3. **Global Model**

   - Uses **all stores & departments** together (pooled data).
   - Applied feature scaling and trained a global regression model.

4. **PyTorch Neural Network**

   - Fully connected feedforward NN trained on scaled features.
   - Compared performance vs. regression models.

5. **(Experimental) LSTM Model**
   - Attempted sequential modeling with LSTM.
   - Performance was not better than regression due to data framing and scale challenges, but it was a useful learning experiment.

---

## ⚙️ Workflow

1. **Data Preprocessing**

   - Merged `features.csv`, `stores.csv`, and `train.csv`.
   - Handled missing values (Markdown features).
   - Added lag features & rolling means.

2. **Exploratory Data Analysis (EDA)**

   - Sales distribution across stores and departments.
   - Seasonal effects (holidays, months).

3. **Modeling**

   - Train/test split based on time (80/20).
   - Baseline: Calendar-only linear regression.
   - Advanced: Lag features + global pooled model.
   - Deep learning: Feedforward NN and LSTM.

4. **Evaluation Metrics**
   - MAE (Mean Absolute Error)
   - RMSE (Root Mean Squared Error)
   - R² Score

---

## 📊 Results

- **Linear Regression (with lags)** performed surprisingly well.
- **Global regression** achieved high R² but suffered from very large RMSE (due to scale).
- **Neural networks (PyTorch)** were able to capture patterns but did not outperform regression.
- **LSTM** (prototype) underperformed due to framing/scaling issues.

---

## 📊 Results & Visualizations

Below are the forecast vs. actual comparisons for different models, along with their evaluation metrics:

---

### 1. Store-Level Model (Calendar + Lags)  
![Store-Level Forecast](images/plot_1.jpg)

**Performance Metrics:**  
- **MAE:** 1557.44  
- **RMSE:** 1819.63  
- **R²:** 0.668  

---

### 2. Global Model (Calendar + Lags)  
![Global Forecast](images/plot1.jpg)

**Performance Metrics:**  
- **MAE:** 1516.02  
- **RMSE:** 8,568,667.59  
- **R²:** 0.982  

---

### 3. PyTorch Model  
![PyTorch Forecast](images/plot2.jpg)

**Performance Metrics:**  
- **MAE:** 1336.99  
- **RMSE:** 2705.88  
- **R²:** 0.985  
