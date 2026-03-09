"""Feature engineering: technical indicators + cross-market signals."""

import pandas as pd
import numpy as np
import ta


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add 15+ technical indicators to OHLCV dataframe."""
    out = df.copy()
    close = out["Close"]
    high = out["High"]
    low = out["Low"]
    volume = out["Volume"]

    # Trend indicators
    out["SMA_10"] = ta.trend.sma_indicator(close, window=10)
    out["SMA_20"] = ta.trend.sma_indicator(close, window=20)
    out["SMA_50"] = ta.trend.sma_indicator(close, window=50)
    out["EMA_12"] = ta.trend.ema_indicator(close, window=12)
    out["EMA_26"] = ta.trend.ema_indicator(close, window=26)
    out["MACD"] = ta.trend.macd_diff(close)
    out["ADX"] = ta.trend.adx(high, low, close)

    # Momentum
    out["RSI"] = ta.momentum.rsi(close)
    out["Stoch_K"] = ta.momentum.stoch(high, low, close)
    out["Williams_R"] = ta.momentum.williams_r(high, low, close)
    out["ROC_10"] = ta.momentum.roc(close, window=10)

    # Volatility
    bb = ta.volatility.BollingerBands(close)
    out["BB_High"] = bb.bollinger_hband()
    out["BB_Low"] = bb.bollinger_lband()
    out["BB_Width"] = bb.bollinger_wband()
    out["ATR"] = ta.volatility.average_true_range(high, low, close)

    # Volume
    out["OBV"] = ta.volume.on_balance_volume(close, volume)
    out["VWAP"] = (close * volume).cumsum() / volume.cumsum()

    # Price-derived
    out["Return_1d"] = close.pct_change(1)
    out["Return_5d"] = close.pct_change(5)
    out["Volatility_10d"] = close.pct_change().rolling(10).std()

    return out


def add_cross_market_features(
    stock_df: pd.DataFrame,
    cross_market_data: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Merge cross-market returns as features (lagged by 1 day to avoid leakage)."""
    out = stock_df.copy()

    for ticker, mkt_df in cross_market_data.items():
        if mkt_df.empty:
            continue
        suffix = ticker.replace("^", "").replace(".", "_")
        mkt_close = mkt_df["Close"].rename(f"Close_{suffix}")
        mkt_ret = mkt_close.pct_change().rename(f"Return_{suffix}")

        # Lag by 1 day to prevent data leakage
        mkt_ret_lagged = mkt_ret.shift(1)
        out = out.join(mkt_ret_lagged, how="left")

    return out


def build_features(
    stock_df: pd.DataFrame,
    cross_market_data: dict[str, pd.DataFrame],
    target_horizon: int = 1,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Build full feature matrix and binary target.

    Target: 1 if close price goes up in `target_horizon` days, else 0.
    """
    df = add_technical_indicators(stock_df)
    df = add_cross_market_features(df, cross_market_data)

    # Target: next-day direction
    df["Target"] = (df["Close"].shift(-target_horizon) > df["Close"]).astype(int)

    # Drop rows with NaN from indicators / target
    df = df.dropna()

    feature_cols = [
        c for c in df.columns
        if c not in ["Open", "High", "Low", "Close", "Volume", "Target"]
    ]

    X = df[feature_cols]
    y = df["Target"]
    return X, y
