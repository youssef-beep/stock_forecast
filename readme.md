# 📈 Stock Price Forecasting — ARIMA vs LSTM

## 📌 Overview
End-to-end time series forecasting on daily closing prices. We compare a deep-learning **LSTM** model with a statistical **SARIMAX (ARIMA)** baseline on Yahoo Finance data (pulled via `yfinance`).

**Highlights**
- Clean train/test split (last 20% as holdout)
- LSTM with early stopping
- SARIMAX single-fit multi-step forecast
- Metrics: **MAE, RMSE, MAPE**
- Exported artifacts and plots for reproducibility

---

## 📂 Project Structure
stock_forecast/
├─ stock_notebook.ipynb
├─ results_stock/
│ ├─ close_history.png
│ ├─ lstm_loss.png
│ ├─ lstm_vs_actual.png
│ ├─ sarimax_vs_actual.png
│ ├─ metrics.csv
│ ├─ lstm_model.keras
│ └─ scaler.joblib
├─ app.py # optional Streamlit app
└─ requirements.txt