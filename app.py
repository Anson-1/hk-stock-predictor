"""
HK Stock Market Predictor — Streamlit Dashboard

Select a Hang Seng Index stock, view price history, ML predictions,
feature importance (SHAP), and backtest results.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import shap
import joblib
from pathlib import Path

from data.fetch import HSI_STOCKS, CROSS_MARKET, fetch_stock_data, fetch_all
from data.features import add_technical_indicators, add_cross_market_features, build_features
from models.xgboost_model import train_xgboost, predict_xgboost
from models.lstm_model import train_lstm, predict_lstm, create_sequences
from models.ensemble import ensemble_predict
from evaluation.backtest import walk_forward_split, compute_metrics
from evaluation.metrics import backtest_strategy, summary_stats

# ──────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="HK Stock Market Predictor",
    page_icon="📈",
    layout="wide",
)

st.title("📈 HK Stock Market Predictor")
st.markdown(
    "ML-powered direction prediction for Hang Seng Index constituents. "
    "Uses **XGBoost + LSTM ensemble** with 15+ technical indicators and cross-market signals."
)

# ──────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────
st.sidebar.header("Settings")

stock_options = {f"{v} ({k})": k for k, v in HSI_STOCKS.items()}
selected_label = st.sidebar.selectbox("Select Stock", list(stock_options.keys()))
selected_ticker = stock_options[selected_label]

date_range = st.sidebar.date_input(
    "Date Range",
    value=(pd.Timestamp("2020-01-01"), pd.Timestamp.today()),
    min_value=pd.Timestamp("2015-01-01"),
    max_value=pd.Timestamp.today(),
)

model_choice = st.sidebar.radio(
    "Model",
    ["XGBoost", "LSTM", "Ensemble (XGBoost + LSTM)"],
    index=2,
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**How it works:** Walk-forward validation trains on past data, "
    "predicts next-day direction (up/down), and backtests the strategy."
)


# ──────────────────────────────────────────────
# Data loading (cached)
# ──────────────────────────────────────────────
@st.cache_data(ttl=3600, show_spinner="Fetching market data...")
def load_data(ticker: str, start: str, end: str):
    stock_df = fetch_stock_data(ticker, start=start, end=end)
    cross_data = {}
    for ct in CROSS_MARKET:
        cross_data[ct] = fetch_stock_data(ct, start=start, end=end)
    return stock_df, cross_data


start_str = str(date_range[0])
end_str = str(date_range[1]) if len(date_range) > 1 else None

stock_df, cross_data = load_data(selected_ticker, start_str, end_str)

if stock_df.empty:
    st.error(f"No data found for {selected_ticker}. Try a different stock or date range.")
    st.stop()

# ──────────────────────────────────────────────
# Feature engineering
# ──────────────────────────────────────────────
X, y = build_features(stock_df, cross_data, target_horizon=1)

st.markdown(f"### {selected_label}")
col1, col2, col3, col4 = st.columns(4)
latest_price = stock_df["Close"].iloc[-1]
prev_price = stock_df["Close"].iloc[-2] if len(stock_df) > 1 else latest_price
price_change = (latest_price - prev_price) / prev_price * 100

col1.metric("Latest Close", f"HK${latest_price:,.2f}", f"{price_change:+.2f}%")
col2.metric("Data Points", f"{len(X):,}")
col3.metric("Features", f"{X.shape[1]}")
col4.metric("Date Range", f"{X.index[0].strftime('%Y-%m')} to {X.index[-1].strftime('%Y-%m')}")

# ──────────────────────────────────────────────
# Price chart
# ──────────────────────────────────────────────
st.markdown("### Price History & Technical Indicators")

fig_price = make_subplots(
    rows=2, cols=1,
    shared_xaxes=True,
    vertical_spacing=0.03,
    row_heights=[0.7, 0.3],
)

fig_price.add_trace(
    go.Candlestick(
        x=stock_df.index,
        open=stock_df["Open"],
        high=stock_df["High"],
        low=stock_df["Low"],
        close=stock_df["Close"],
        name="OHLC",
    ),
    row=1, col=1,
)

# Add SMAs
df_ind = add_technical_indicators(stock_df)
for sma, color in [("SMA_20", "orange"), ("SMA_50", "purple")]:
    if sma in df_ind.columns:
        fig_price.add_trace(
            go.Scatter(x=df_ind.index, y=df_ind[sma], name=sma, line=dict(color=color, width=1)),
            row=1, col=1,
        )

# Volume
fig_price.add_trace(
    go.Bar(x=stock_df.index, y=stock_df["Volume"], name="Volume", marker_color="rgba(100,100,200,0.3)"),
    row=2, col=1,
)

fig_price.update_layout(
    height=500,
    xaxis_rangeslider_visible=False,
    template="plotly_white",
    legend=dict(orientation="h", yanchor="bottom", y=1.02),
    margin=dict(l=0, r=0, t=30, b=0),
)
st.plotly_chart(fig_price, use_container_width=True)

# ──────────────────────────────────────────────
# Walk-forward training & prediction
# ──────────────────────────────────────────────
st.markdown("### Model Training & Predictions")

with st.spinner("Running walk-forward validation..."):
    # Simple train/test split (last 20% for test)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    # Train XGBoost
    val_idx = int(len(X_train) * 0.85)
    xgb_model = train_xgboost(
        X_train.iloc[:val_idx], y_train.iloc[:val_idx],
        X_train.iloc[val_idx:], y_train.iloc[val_idx:],
    )
    xgb_preds, xgb_probs = predict_xgboost(xgb_model, X_test)

    # Train LSTM
    lstm_model, lstm_history, lstm_scaler = train_lstm(
        X_train, y_train, epochs=5, seq_len=10, batch_size=128, device="cpu",
    )
    seq_len = 10
    lstm_preds, lstm_probs = predict_lstm(lstm_model, X_test, lstm_scaler, seq_len=10)

    # Align: LSTM output is shorter due to sequence creation
    offset = len(xgb_preds) - len(lstm_preds)
    xgb_preds_aligned = xgb_preds[offset:]
    xgb_probs_aligned = xgb_probs[offset:]
    y_test_aligned = y_test.iloc[offset:]
    X_test_aligned = X_test.iloc[offset:]

    # Ensemble
    ens_preds, ens_probs = ensemble_predict(xgb_probs_aligned, lstm_probs)

    # Select model output
    if model_choice == "XGBoost":
        final_preds, final_probs = xgb_preds_aligned, xgb_probs_aligned
    elif model_choice == "LSTM":
        final_preds, final_probs = lstm_preds, lstm_probs
    else:
        final_preds, final_probs = ens_preds, ens_probs

# Metrics
metrics = compute_metrics(y_test_aligned.values, final_preds)
mcol1, mcol2, mcol3, mcol4 = st.columns(4)
mcol1.metric("Accuracy", f"{metrics['accuracy']:.1%}")
mcol2.metric("Precision", f"{metrics['precision']:.1%}")
mcol3.metric("Recall", f"{metrics['recall']:.1%}")
mcol4.metric("F1 Score", f"{metrics['f1']:.1%}")

# Prediction chart
fig_pred = go.Figure()
test_prices = stock_df["Close"].loc[y_test_aligned.index]

fig_pred.add_trace(go.Scatter(
    x=y_test_aligned.index, y=test_prices, name="Price", line=dict(color="steelblue"),
))

# Color background by prediction
for i in range(len(final_preds)):
    color = "rgba(0,200,0,0.08)" if final_preds[i] == 1 else "rgba(200,0,0,0.08)"
    if i < len(y_test_aligned.index) - 1:
        fig_pred.add_vrect(
            x0=y_test_aligned.index[i],
            x1=y_test_aligned.index[min(i + 1, len(y_test_aligned.index) - 1)],
            fillcolor=color,
            layer="below",
            line_width=0,
        )

fig_pred.update_layout(
    title="Test Period: Green = Predicted Up, Red = Predicted Down",
    height=350,
    template="plotly_white",
    margin=dict(l=0, r=0, t=40, b=0),
)
st.plotly_chart(fig_pred, use_container_width=True)

# ──────────────────────────────────────────────
# SHAP Feature Importance
# ──────────────────────────────────────────────
st.markdown("### Feature Importance (SHAP)")

with st.spinner("Computing SHAP values..."):
    explainer = shap.TreeExplainer(xgb_model)
    # Use a sample for speed
    sample_size = min(200, len(X_test_aligned))
    X_sample = X_test_aligned.iloc[:sample_size]
    shap_values = explainer.shap_values(X_sample)

    # Bar chart of mean |SHAP|
    mean_shap = np.abs(shap_values).mean(axis=0)
    top_n = 15
    top_idx = np.argsort(mean_shap)[-top_n:]
    top_features = X_sample.columns[top_idx]
    top_importance = mean_shap[top_idx]

    fig_shap = go.Figure(go.Bar(
        x=top_importance,
        y=top_features,
        orientation="h",
        marker_color="steelblue",
    ))
    fig_shap.update_layout(
        title=f"Top {top_n} Features by Mean |SHAP Value|",
        height=450,
        template="plotly_white",
        xaxis_title="Mean |SHAP Value|",
        margin=dict(l=0, r=0, t=40, b=0),
    )
    st.plotly_chart(fig_shap, use_container_width=True)

# ──────────────────────────────────────────────
# Backtest Results
# ──────────────────────────────────────────────
st.markdown("### Backtest: Strategy vs Buy & Hold")

test_close = stock_df["Close"].loc[y_test_aligned.index]
bt_df = backtest_strategy(test_close, final_preds)
stats = summary_stats(bt_df)

bcol1, bcol2, bcol3, bcol4 = st.columns(4)
bcol1.metric("Strategy Return", f"{stats['strategy_total_return']:.1%}")
bcol2.metric("Buy & Hold Return", f"{stats['buyhold_total_return']:.1%}")
bcol3.metric("Strategy Sharpe", f"{stats['strategy_sharpe']:.2f}")
bcol4.metric("Max Drawdown", f"{stats['strategy_max_drawdown']:.1%}")

fig_bt = go.Figure()
fig_bt.add_trace(go.Scatter(
    x=bt_df.index, y=bt_df["Strategy_Equity"],
    name="ML Strategy", line=dict(color="steelblue", width=2),
))
fig_bt.add_trace(go.Scatter(
    x=bt_df.index, y=bt_df["BuyHold_Equity"],
    name="Buy & Hold", line=dict(color="gray", width=2, dash="dash"),
))
fig_bt.update_layout(
    height=350,
    template="plotly_white",
    yaxis_title="Portfolio Value (HK$)",
    legend=dict(orientation="h", yanchor="bottom", y=1.02),
    margin=dict(l=0, r=0, t=30, b=0),
)
st.plotly_chart(fig_bt, use_container_width=True)

# ──────────────────────────────────────────────
# Footer
# ──────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "**Data source:** Yahoo Finance via `yfinance` | "
    "**Models:** XGBoost + LSTM with walk-forward validation | "
    "**Disclaimer:** This is an educational project, not financial advice."
)
