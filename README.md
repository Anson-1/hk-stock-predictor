# HK Stock Market Predictor

ML-powered stock direction prediction for Hang Seng Index constituents using an **XGBoost + LSTM ensemble** with walk-forward validation.

## Features

- **10 HSI stocks** — Tencent, Alibaba, HSBC, CCB, AIA, Meituan, NetEase, HKEX, Xiaomi, Ping An
- **15+ technical indicators** — SMA, EMA, MACD, RSI, Bollinger Bands, ATR, OBV, and more
- **Cross-market signals** — S&P 500 and Shanghai Composite returns (lagged to prevent leakage)
- **Walk-forward validation** — proper time-series evaluation, no data leakage
- **SHAP feature importance** — model interpretability with TreeExplainer
- **Interactive dashboard** — Streamlit app with stock selector, candlestick charts, predictions, and backtest

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project Structure

```
hk-stock-predictor/
├── data/
│   ├── fetch.py          # Yahoo Finance data fetcher
│   └── features.py       # Technical indicators & cross-market features
├── models/
│   ├── xgboost_model.py  # XGBoost classifier
│   ├── lstm_model.py     # LSTM neural network
│   └── ensemble.py       # Weighted ensemble
├── evaluation/
│   ├── backtest.py       # Walk-forward validation
│   └── metrics.py        # Sharpe ratio, drawdown, win rate
├── app.py                # Streamlit dashboard
├── requirements.txt
└── README.md
```

## Models

### XGBoost
- Gradient boosting classifier with regularization
- Early stopping on validation set
- Handles missing values and mixed feature types natively

### LSTM
- 2-layer LSTM with dropout
- 20-day sliding window sequences
- StandardScaler normalization

### Ensemble
- Weighted average: 60% XGBoost + 40% LSTM
- XGBoost weighted higher as it typically outperforms on tabular data

## Evaluation

- **Walk-forward validation**: expanding training window, no future data leakage
- **Metrics**: accuracy, precision, recall, F1 score
- **Backtest**: long/flat strategy vs buy-and-hold benchmark
- **Risk metrics**: Sharpe ratio, max drawdown, win rate

## Tech Stack

Python | XGBoost | PyTorch | SHAP | Streamlit | Plotly | yfinance | ta-lib (ta)

## Disclaimer

This is an educational portfolio project. Not financial advice. Past performance does not guarantee future results.
