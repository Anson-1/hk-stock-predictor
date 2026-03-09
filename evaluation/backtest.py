"""Walk-forward validation and backtesting engine."""

import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def walk_forward_split(
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    train_ratio: float = 0.7,
) -> list[tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]]:
    """
    Time-series walk-forward split. No shuffling — preserves temporal order.

    Each fold uses an expanding training window and a fixed-size test window.
    """
    n = len(X)
    test_size = n // (n_splits + 1)
    splits = []

    for i in range(n_splits):
        train_end = test_size * (i + 1) + int(n * train_ratio) // n_splits
        train_end = min(train_end, n - test_size)
        test_start = train_end
        test_end = test_start + test_size

        if test_end > n:
            break

        X_train = X.iloc[:train_end]
        y_train = y.iloc[:train_end]
        X_test = X.iloc[test_start:test_end]
        y_test = y.iloc[test_start:test_end]

        splits.append((X_train, y_train, X_test, y_test))

    return splits


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute classification metrics."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
