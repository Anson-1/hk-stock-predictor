"""Fetch historical OHLCV data for HSI stocks and cross-market indices."""

import yfinance as yf
import pandas as pd

# Top 10 Hang Seng Index constituents (by weight)
HSI_STOCKS = {
    "0700.HK": "Tencent",
    "9988.HK": "Alibaba",
    "0005.HK": "HSBC",
    "0939.HK": "CCB",
    "1299.HK": "AIA",
    "3690.HK": "Meituan",
    "9999.HK": "NetEase",
    "0388.HK": "HKEX",
    "1810.HK": "Xiaomi",
    "2318.HK": "Ping An",
}

# Cross-market indices
CROSS_MARKET = {
    "^GSPC": "S&P 500",
    "000001.SS": "Shanghai Composite",
    "^HSI": "Hang Seng Index",
}


def fetch_stock_data(
    ticker: str,
    start: str = "2020-01-01",
    end: str | None = None,
) -> pd.DataFrame:
    """Fetch OHLCV data for a single ticker."""
    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)
    df.index = pd.DatetimeIndex(df.index)
    return df


def fetch_all(
    start: str = "2020-01-01",
    end: str | None = None,
) -> dict[str, pd.DataFrame]:
    """Fetch data for all HSI stocks and cross-market indices."""
    all_tickers = {**HSI_STOCKS, **CROSS_MARKET}
    data = {}
    for ticker, name in all_tickers.items():
        df = fetch_stock_data(ticker, start=start, end=end)
        if not df.empty:
            data[ticker] = df
    return data
