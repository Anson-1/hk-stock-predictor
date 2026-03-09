"""Simple LSTM model for stock direction prediction."""

import os
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Prevent OpenMP thread contention with XGBoost on macOS
torch.set_num_threads(1)


class StockLSTM(nn.Module):
    """LSTM classifier for binary direction prediction."""

    def __init__(self, input_size: int, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h_n, _) = self.lstm(x)
        out = self.fc(h_n[-1])
        return out.squeeze(-1)


def create_sequences(
    X: np.ndarray,
    y: np.ndarray,
    seq_len: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Create sliding-window sequences for LSTM input."""
    Xs, ys = [], []
    for i in range(seq_len, len(X)):
        Xs.append(X[i - seq_len : i])
        ys.append(y[i])
    return np.array(Xs), np.array(ys)


def train_lstm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame | None = None,
    y_val: pd.Series | None = None,
    seq_len: int = 20,
    epochs: int = 50,
    batch_size: int = 64,
    lr: float = 1e-3,
    device: str = "cpu",
) -> tuple[StockLSTM, dict]:
    """Train LSTM model and return model + training history."""
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train.values)
    X_seq, y_seq = create_sequences(X_scaled, y_train.values, seq_len)

    dataset = TensorDataset(
        torch.FloatTensor(X_seq),
        torch.FloatTensor(y_seq),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = StockLSTM(input_size=X_train.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    history = {"train_loss": [], "val_loss": []}

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(xb)
        history["train_loss"].append(epoch_loss / len(dataset))

        # Validation
        if X_val is not None and y_val is not None:
            model.eval()
            X_val_scaled = scaler.transform(X_val.values)
            X_val_seq, y_val_seq = create_sequences(X_val_scaled, y_val.values, seq_len)
            with torch.no_grad():
                val_logits = model(torch.FloatTensor(X_val_seq).to(device))
                val_loss = criterion(val_logits, torch.FloatTensor(y_val_seq).to(device))
                history["val_loss"].append(val_loss.item())

    return model, history, scaler


def predict_lstm(
    model: StockLSTM,
    X: pd.DataFrame,
    scaler,
    seq_len: int = 20,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Return predictions and probabilities."""
    model.eval()
    X_scaled = scaler.transform(X.values)
    X_seq, _ = create_sequences(X_scaled, np.zeros(len(X_scaled)), seq_len)

    with torch.no_grad():
        logits = model(torch.FloatTensor(X_seq).to(device))
        probs = torch.sigmoid(logits).cpu().numpy()

    preds = (probs >= 0.5).astype(int)
    return preds, probs
