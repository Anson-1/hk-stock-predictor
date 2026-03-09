"""Ensemble: combine XGBoost and LSTM predictions."""

import numpy as np


def ensemble_predict(
    xgb_probs: np.ndarray,
    lstm_probs: np.ndarray,
    xgb_weight: float = 0.6,
    threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Weighted average ensemble of XGBoost and LSTM probabilities.

    XGBoost typically performs better on tabular data, so default weight is higher.
    """
    combined_probs = xgb_weight * xgb_probs + (1 - xgb_weight) * lstm_probs
    preds = (combined_probs >= threshold).astype(int)
    return preds, combined_probs
