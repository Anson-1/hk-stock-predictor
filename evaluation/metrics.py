"""Portfolio-level backtest metrics: returns, Sharpe, drawdown."""

import pandas as pd
import numpy as np


def backtest_strategy(
    prices: pd.Series,
    predictions: np.ndarray,
    initial_capital: float = 100_000.0,
) -> pd.DataFrame:
    """
    Simple long/flat strategy backtest.

    prediction=1 → long (buy/hold), prediction=0 → flat (cash).
    """
    # Align predictions with prices
    prices = prices.iloc[-len(predictions):]
    returns = prices.pct_change().fillna(0).values

    strategy_returns = predictions * returns
    buy_hold_returns = returns

    equity_strategy = initial_capital * (1 + pd.Series(strategy_returns)).cumprod()
    equity_buyhold = initial_capital * (1 + pd.Series(buy_hold_returns)).cumprod()

    result = pd.DataFrame({
        "Date": prices.index[-len(predictions):],
        "Price": prices.values,
        "Prediction": predictions,
        "Strategy_Return": strategy_returns,
        "BuyHold_Return": buy_hold_returns,
        "Strategy_Equity": equity_strategy.values,
        "BuyHold_Equity": equity_buyhold.values,
    })
    result.set_index("Date", inplace=True)
    return result


def compute_sharpe(returns: np.ndarray, risk_free: float = 0.0, periods: int = 252) -> float:
    """Annualized Sharpe ratio."""
    excess = returns - risk_free / periods
    if np.std(excess) == 0:
        return 0.0
    return float(np.mean(excess) / np.std(excess) * np.sqrt(periods))


def compute_max_drawdown(equity: np.ndarray) -> float:
    """Maximum drawdown from peak."""
    peak = np.maximum.accumulate(equity)
    drawdown = (equity - peak) / peak
    return float(np.min(drawdown))


def compute_win_rate(returns: np.ndarray) -> float:
    """Fraction of positive return days."""
    trading_days = returns[returns != 0]
    if len(trading_days) == 0:
        return 0.0
    return float(np.sum(trading_days > 0) / len(trading_days))


def summary_stats(backtest_df: pd.DataFrame) -> dict:
    """Compute summary statistics for a backtest."""
    strat_ret = backtest_df["Strategy_Return"].values
    bh_ret = backtest_df["BuyHold_Return"].values

    return {
        "strategy_total_return": float(
            (backtest_df["Strategy_Equity"].iloc[-1] / backtest_df["Strategy_Equity"].iloc[0]) - 1
        ),
        "buyhold_total_return": float(
            (backtest_df["BuyHold_Equity"].iloc[-1] / backtest_df["BuyHold_Equity"].iloc[0]) - 1
        ),
        "strategy_sharpe": compute_sharpe(strat_ret),
        "buyhold_sharpe": compute_sharpe(bh_ret),
        "strategy_max_drawdown": compute_max_drawdown(backtest_df["Strategy_Equity"].values),
        "buyhold_max_drawdown": compute_max_drawdown(backtest_df["BuyHold_Equity"].values),
        "win_rate": compute_win_rate(strat_ret),
        "num_trades": int(np.sum(np.diff(backtest_df["Prediction"].values) != 0)),
    }
