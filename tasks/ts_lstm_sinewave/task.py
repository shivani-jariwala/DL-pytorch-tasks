"""
LSTM Time-Series Forecasting on Synthetic Sine Wave

New contributions over existing tasks:
  - New dataset TYPE: sequential time-series (sliding window)
  - New architecture: LSTM-based regression
  - New training feature: gradient clipping to prevent exploding gradients

Mathematical formulation:
  h_t = LSTM(x_t, h_{t-1})
  y_hat = W_out * h_T + b_out
  Loss = (1/N) sum( (y_hat_i - y_i)^2 )
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Required protocol functions
# ---------------------------------------------------------------------------

def get_task_metadata():
    return {
        "task_name": "ts_lstm_sinewave",
        "task_type": "regression",
        "description": "LSTM time-series forecasting on a synthetic sine wave",
        "model_type": "lstm",
        "loss_type": "mse",
        "new_features": ["time_series_dataset", "lstm_architecture", "gradient_clipping"],
    }


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_dataloaders(
    n_points=2000,
    seq_len=30,
    train_ratio=0.8,
    batch_size=64,
):
    """
    Generate y = sin(t) + 0.5*cos(2t) and carve sliding windows.

    Each sample: (X, y) where
        X = series[i : i+seq_len]          shape (seq_len, 1)
        y = series[i+seq_len]              shape (1,)
    """
    t = np.linspace(0, 8 * np.pi, n_points)
    series = np.sin(t) + 0.5 * np.cos(2 * t)

    X_windows, y_targets = [], []
    for i in range(len(series) - seq_len):
        X_windows.append(series[i : i + seq_len])
        y_targets.append(series[i + seq_len])

    X_windows = torch.FloatTensor(np.array(X_windows)).unsqueeze(-1)  # (N, seq_len, 1)
    y_targets = torch.FloatTensor(np.array(y_targets)).unsqueeze(-1)  # (N, 1)

    n_train = int(len(X_windows) * train_ratio)
    train_ds = TensorDataset(X_windows[:n_train], y_targets[:n_train])
    val_ds   = TensorDataset(X_windows[n_train:], y_targets[n_train:])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


class LSTMForecaster(nn.Module):
    """Single-layer LSTM that reads a window and predicts the next value."""

    def __init__(self, input_dim=1, hidden_dim=64, num_layers=2, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        # x: (batch, seq_len, 1)
        lstm_out, _ = self.lstm(x)          # (batch, seq_len, hidden)
        last_hidden = lstm_out[:, -1, :]    # (batch, hidden)
        return self.fc(last_hidden)         # (batch, 1)


def build_model(device=None):
    device = device or get_device()
    model = LSTMForecaster(input_dim=1, hidden_dim=64, num_layers=2, dropout=0.1)
    return model.to(device)


def train(model, train_loader, val_loader, epochs=60, lr=1e-3, clip_value=1.0):
    """
    Train with Adam + gradient clipping (the new feature).
    Gradient clipping caps the global norm of all gradients so that
    large backpropagated signals in the LSTM don't blow up weights.
    """
    device = next(model.parameters()).device
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)

    history = {"train_loss": [], "val_loss": []}

    for epoch in range(epochs):
        model.train()
        running = 0.0
        n = 0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            pred = model(X_batch)
            loss = criterion(pred, y_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip_value)
            optimizer.step()
            running += loss.item() * X_batch.size(0)
            n += X_batch.size(0)

        scheduler.step()
        history["train_loss"].append(running / n)

        val_metrics = evaluate(model, val_loader)
        history["val_loss"].append(val_metrics["mse"])

        if (epoch + 1) % 10 == 0:
            print(
                f"Epoch [{epoch+1}/{epochs}]  "
                f"Train MSE: {history['train_loss'][-1]:.6f}  "
                f"Val MSE: {val_metrics['mse']:.6f}  "
                f"Val R2: {val_metrics['r2']:.4f}"
            )

    return history


def evaluate(model, data_loader):
    device = next(model.parameters()).device
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for X_b, y_b in data_loader:
            X_b = X_b.to(device)
            preds.append(model(X_b).cpu())
            targets.append(y_b)
    preds   = torch.cat(preds)
    targets = torch.cat(targets)

    mse = torch.mean((preds - targets) ** 2).item()
    ss_res = torch.sum((targets - preds) ** 2).item()
    ss_tot = torch.sum((targets - targets.mean()) ** 2).item()
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    return {"mse": mse, "r2": r2}


def predict(model, data_loader):
    device = next(model.parameters()).device
    model.eval()
    all_preds = []
    with torch.no_grad():
        for X_b, _ in data_loader:
            all_preds.append(model(X_b.to(device)).cpu())
    return torch.cat(all_preds).numpy()


def save_artifacts(model, history, metrics, output_dir=OUTPUT_DIR):
    os.makedirs(output_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(output_dir, "model.pth"))
    with open(os.path.join(output_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(output_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)
    print(f"Artifacts saved to {output_dir}")


# ---------------------------------------------------------------------------
# Main – train, evaluate, assert, exit
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("LSTM Time-Series Forecasting – Sine Wave")
    print("=" * 60)

    set_seed(42)
    device = get_device()
    print(f"Device: {device}")

    train_loader, val_loader = make_dataloaders()
    model = build_model(device)
    print(f"Model:\n{model}\n")

    history = train(model, train_loader, val_loader, epochs=60, lr=1e-3, clip_value=1.0)

    train_metrics = evaluate(model, train_loader)
    val_metrics   = evaluate(model, val_loader)

    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)
    print(f"Train  MSE: {train_metrics['mse']:.6f}   R2: {train_metrics['r2']:.4f}")
    print(f"Val    MSE: {val_metrics['mse']:.6f}   R2: {val_metrics['r2']:.4f}")

    save_artifacts(model, history, {"train": train_metrics, "val": val_metrics})

    # Quality gates
    print("\nQUALITY CHECKS")
    passed = True

    ok = val_metrics["r2"] > 0.90
    print(f"  {'PASS' if ok else 'FAIL'}: Val R2 > 0.90  (got {val_metrics['r2']:.4f})")
    passed = passed and ok

    ok = val_metrics["mse"] < 0.05
    print(f"  {'PASS' if ok else 'FAIL'}: Val MSE < 0.05  (got {val_metrics['mse']:.6f})")
    passed = passed and ok

    ok = history["train_loss"][-1] < history["train_loss"][0]
    print(f"  {'PASS' if ok else 'FAIL'}: Loss decreased during training")
    passed = passed and ok

    if passed:
        print("\nAll checks passed!")
        return 0
    else:
        print("\nSome checks FAILED!")
        return 1


if __name__ == "__main__":
    sys.exit(main())
