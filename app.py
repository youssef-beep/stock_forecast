# app.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import datetime as dt
import joblib
import yfinance as yf
import warnings
warnings.filterwarnings("ignore")

import tensorflow as tf
from tensorflow import keras

st.set_page_config(page_title="Stock Forecast — LSTM", page_icon="📈", layout="wide")
st.title("📈 Stock Price Forecast — LSTM vs Actual")

RESULTS_DIR = Path("results_stock")
MODEL_PATH  = RESULTS_DIR / "lstm_model.keras"
SCALER_PATH = RESULTS_DIR / "scaler.joblib"

# ---------- Load artifacts ----------
@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.exists() or not SCALER_PATH.exists():
        return None, None
    model = keras.models.load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler

model, scaler = load_artifacts()
if model is None or scaler is None:
    st.error("❌ Trained model or scaler not found. Make sure you ran the notebook and saved:\n"
             " - results_stock/lstm_model.keras\n - results_stock/scaler.joblib")
    st.stop()

# Infer WINDOW from model input shape
try:
    WINDOW = int(model.input_shape[1])
except Exception:
    WINDOW = 60  # fallback
st.caption(f"Model window size: **{WINDOW}** timesteps")

# ---------- Sidebar controls ----------
st.sidebar.header("⚙️ Settings")
ticker = st.sidebar.text_input("Ticker", value="AAPL")
period = st.sidebar.selectbox("History Period", ["1y", "2y", "5y", "10y", "max"], index=2)
interval = st.sidebar.selectbox("Interval", ["1d", "1wk", "1mo"], index=0)
horizon = st.sidebar.slider("Forecast horizon (days)", 5, 60, 10)
use_uploaded = st.sidebar.checkbox("Use uploaded CSV instead of yfinance", value=False)

uploaded = None
if use_uploaded:
    uploaded = st.sidebar.file_uploader("Upload CSV with Date, Close columns", type=["csv"])

st.sidebar.divider()
st.sidebar.write("**Tip:** This LSTM was trained on one series (e.g., AAPL). "
                 "Using it on a very different series may be less accurate.")

# ---------- Load data ----------
@st.cache_data(show_spinner=False)
def load_yf(ticker, period, interval):
    df = yf.download(ticker, period=period, interval=interval)
    df = df[["Close"]].dropna().copy()
    df.index = pd.to_datetime(df.index)
    return df

if uploaded is not None:
    raw = pd.read_csv(uploaded)
    # try common schemas
    if "Date" in raw.columns and "Close" in raw.columns:
        raw["Date"] = pd.to_datetime(raw["Date"])
        data = raw.set_index("Date")[["Close"]].sort_index().dropna()
    else:
        st.error("CSV must have at least 'Date' and 'Close' columns.")
        st.stop()
    st.success("✅ Loaded data from uploaded CSV")
else:
    data = load_yf(ticker, period, interval)
    if data.empty:
        st.error("No data downloaded. Check ticker/period/interval.")
        st.stop()
    st.success(f"✅ Loaded {ticker} from yfinance")

# Need enough points for the window
if len(data) < WINDOW + 1:
    st.error(f"Not enough data points ({len(data)}) for model window ({WINDOW}). Choose longer period.")
    st.stop()

# ---------- Train/Test split for quick metrics (last 20% as test) ----------
split_idx = int(len(data) * 0.8)
train_df = data.iloc[:split_idx].copy()
test_df  = data.iloc[split_idx:].copy()

# ---------- Helpers ----------
def scale_series(series: np.ndarray) -> np.ndarray:
    """Scale using the prefit scaler (expects shape Nx1)."""
    return scaler.transform(series.reshape(-1, 1)).flatten()

def inverse_scale(arr_scaled: np.ndarray) -> np.ndarray:
    return scaler.inverse_transform(arr_scaled.reshape(-1, 1)).flatten()

def make_sequences(series_scaled: np.ndarray, window: int):
    X, y = [], []
    for i in range(window, len(series_scaled)):
        X.append(series_scaled[i-window:i])
        y.append(series_scaled[i])
    X = np.array(X)[..., np.newaxis]
    y = np.array(y)
    return X, y

def recursive_forecast(last_window_raw: np.ndarray, days: int) -> np.ndarray:
    """
    last_window_raw: last WINDOW raw prices (shape: (WINDOW,))
    Returns next 'days' raw-price predictions using recursive LSTM.
    """
    seq = scale_series(last_window_raw)
    seq = seq.tolist()
    out_scaled = []
    for _ in range(days):
        x = np.array(seq[-WINDOW:])[np.newaxis, :, np.newaxis]
        yhat = model.predict(x, verbose=0).flatten()[0]
        out_scaled.append(yhat)
        seq.append(yhat)
    return inverse_scale(np.array(out_scaled))

def metrics(y_true, y_pred):
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    return {"MAE": mae, "RMSE": rmse, "MAPE%": mape}

# ---------- In-sample test evaluation (sanity check) ----------
# Build LSTM test inputs aligned to test segment
train_scaled = scale_series(train_df["Close"].values)
test_scaled  = scale_series(test_df["Close"].values)

X_test, y_test_scaled = make_sequences(np.r_[train_scaled[-WINDOW:], test_scaled], WINDOW)
pred_test_scaled = model.predict(X_test, verbose=0).flatten()

y_test = inverse_scale(y_test_scaled)
y_pred = inverse_scale(pred_test_scaled)

# Align dates
test_dates = test_df.index
eval_dates = test_dates  # by construction above

eval_metrics = metrics(y_true=y_test, y_pred=y_pred)

# ---------- Forecast N future days ----------
last_window_raw = data["Close"].values[-WINDOW:]
future_pred = recursive_forecast(last_window_raw, horizon)

# Build future date index with same step as history
if len(data.index) >= 2:
    freq = pd.infer_freq(data.index)
else:
    freq = None
if freq is None:
    # fallback to calendar days for 1d, otherwise weekly/monthly offsets
    if interval == "1wk":
        future_idx = pd.date_range(start=data.index[-1] + pd.Timedelta(weeks=1),
                                   periods=horizon, freq="W")
    elif interval == "1mo":
        future_idx = pd.date_range(start=data.index[-1] + pd.offsets.MonthBegin(1),
                                   periods=horizon, freq="MS")
    else:
        future_idx = pd.date_range(start=data.index[-1] + pd.Timedelta(days=1),
                                   periods=horizon, freq="D")
else:
    future_idx = pd.date_range(start=data.index[-1] + pd.tseries.frequencies.to_offset(freq),
                               periods=horizon, freq=freq)

# ---------- Plot ----------
st.subheader("📉 History & 📈 Forecast")
fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(data.index, data["Close"].values, label=f"{ticker} — Close", linewidth=1.5)
ax.plot(eval_dates, y_pred, label="LSTM (test segment)", linewidth=1.5)
ax.plot(future_idx, future_pred, label=f"LSTM Forecast (+{horizon})", linewidth=2)
ax.set_title(f"{ticker} — Close, LSTM test fit & {horizon}-step forecast")
ax.set_ylabel("Price")
ax.legend()
ax.grid(True, alpha=0.3)
st.pyplot(fig)

# ---------- Metrics table ----------
st.subheader("🧪 Test Metrics (last 20% of series)")
m_df = pd.DataFrame([eval_metrics]).round(4)
st.dataframe(m_df, use_container_width=True)

# ---------- Download forecast ----------
out_df = pd.DataFrame({"date": future_idx, "forecast": future_pred})
csv = out_df.to_csv(index=False).encode("utf-8")
st.download_button("⬇️ Download forecast CSV", csv, file_name=f"{ticker}_forecast_{horizon}.csv")

st.caption("Note: The model/scaler were trained in the notebook. If you retrain with another ticker/period, "
           "re-save artifacts in results_stock/ and refresh this app.")
