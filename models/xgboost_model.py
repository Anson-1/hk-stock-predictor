"""XGBoost classifier for stock direction prediction."""

import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report


def train_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame | None = None,
    y_val: pd.Series | None = None,
) -> XGBClassifier:
    """Train XGBoost with sensible defaults for stock prediction."""
    # Handle class imbalance
    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()
    scale = n_neg / n_pos if n_pos > 0 else 1.0

    model = XGBClassifier(
        n_estimators=500,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        scale_pos_weight=scale,
        min_child_weight=3,
        random_state=42,
        eval_metric="logloss",
        early_stopping_rounds=50 if X_val is not None else None,
    )

    fit_params: dict = {}
    if X_val is not None and y_val is not None:
        fit_params["eval_set"] = [(X_val, y_val)]
        fit_params["verbose"] = False

    model.fit(X_train, y_train, **fit_params)
    return model


def predict_xgboost(
    model: XGBClassifier,
    X: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Return predictions and probabilities."""
    preds = model.predict(X)
    probs = model.predict_proba(X)[:, 1]
    return preds, probs
