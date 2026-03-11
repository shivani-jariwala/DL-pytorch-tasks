"""
Wide & Deep Network for Regression on California Housing

New contributions over existing tasks:
  - New architecture: Wide & Deep (linear branch + DNN branch fused)
  - New optimiser: AdamW (decoupled weight decay, distinct from Adam)
  - New scheduler: CosineAnnealingWarmRestarts (periodic LR resets)
  - New training feature: early stopping with checkpoint restore

Architecture:
  wide_output  = X @ W_wide + b_wide          (linear memorisation)
  deep_output  = MLP(X)                        (non-linear generalisation)
  y_hat        = wide_output + deep_output     (fusion)

NOTE: linreg_lvl4_sklearn_production also uses California Housing, but only
as a standard linear regression / sklearn comparison. This task introduces
the Wide & Deep *architecture*, AdamW, and warm restarts — none of which
appear in any existing task.
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import StandardScaler

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def get_task_metadata():
    return {
        "task_name": "widedeep_wine_regression",
        "task_type": "regression",
        "description": "Wide & Deep network on California Housing with AdamW + warm restarts",
        "model_type": "wide_and_deep",
        "loss_type": "mse",
        "new_features": [
            "wide_and_deep_architecture",
            "adamw_optimizer",
            "cosine_annealing_warm_restarts",
            "early_stopping",
        ],
    }


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_dataloaders(train_ratio=0.8, batch_size=128):
    """
    California Housing: 20 640 samples, 8 features → predict median house value.
    Both X and y are standardised for stable training.
    """
    data = fetch_california_housing()
    X, y = data.data.astype(np.float32), data.target.astype(np.float32)

    scaler_x = StandardScaler().fit(X)
    scaler_y = StandardScaler().fit(y.reshape(-1, 1))
    X = scaler_x.transform(X)
    y = scaler_y.transform(y.reshape(-1, 1)).ravel()

    idx = np.random.permutation(len(X))
    X, y = X[idx], y[idx]

    n_train = int(len(X) * train_ratio)
    X_tr = torch.from_numpy(X[:n_train])
    y_tr = torch.from_numpy(y[:n_train]).unsqueeze(1)
    X_val = torch.from_numpy(X[n_train:])
    y_val = torch.from_numpy(y[n_train:]).unsqueeze(1)

    train_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(TensorDataset(X_val, y_val), batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


class WideAndDeep(nn.Module):
    """
    Wide branch  – single Linear (memorises direct feature-target correlations)
    Deep branch  – 3-layer MLP with ReLU + Dropout (learns non-linear interactions)
    The two outputs are summed — this fusion lets the model both memorise and
    generalise simultaneously.
    """

    def __init__(self, input_dim=8, deep_hidden=64, deep_layers=3, dropout=0.15):
        super().__init__()
        self.wide = nn.Linear(input_dim, 1)

        layers = []
        in_dim = input_dim
        for _ in range(deep_layers):
            layers += [nn.Linear(in_dim, deep_hidden), nn.ReLU(), nn.Dropout(dropout)]
            in_dim = deep_hidden
        layers.append(nn.Linear(deep_hidden, 1))
        self.deep = nn.Sequential(*layers)

    def forward(self, x):
        return self.wide(x) + self.deep(x)


def build_model(device=None, input_dim=8):
    device = device or get_device()
    return WideAndDeep(input_dim=input_dim).to(device)


def train(model, train_loader, val_loader, epochs=60, lr=3e-3, weight_decay=1e-2,
          patience=15):
    """
    AdamW + CosineAnnealingWarmRestarts + early stopping.

    AdamW differs from Adam by decoupling weight decay from the gradient update,
    which gives better generalisation.

    CosineAnnealingWarmRestarts periodically resets the LR, helping escape
    sharp minima and improving final convergence.

    Early stopping restores the best checkpoint when val loss stalls.
    """
    device = next(model.parameters()).device
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=20, T_mult=2)

    history = {"train_loss": [], "val_loss": []}
    best_val, best_state, wait = float("inf"), None, 0

    for epoch in range(epochs):
        model.train()
        running, n = 0.0, 0
        for X_b, y_b in train_loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X_b), y_b)
            loss.backward()
            optimizer.step()
            running += loss.item() * X_b.size(0)
            n += X_b.size(0)
        scheduler.step()

        history["train_loss"].append(running / n)
        val_m = evaluate(model, val_loader)
        history["val_loss"].append(val_m["mse"])

        if val_m["mse"] < best_val:
            best_val = val_m["mse"]
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"  Early stopping at epoch {epoch+1}")
                break

        if (epoch + 1) % 10 == 0:
            print(
                f"Epoch [{epoch+1}/{epochs}]  "
                f"Train MSE: {history['train_loss'][-1]:.6f}  "
                f"Val MSE: {val_m['mse']:.6f}  Val R2: {val_m['r2']:.4f}"
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    return history


def evaluate(model, data_loader):
    device = next(model.parameters()).device
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for X_b, y_b in data_loader:
            preds.append(model(X_b.to(device)).cpu())
            targets.append(y_b)
    preds, targets = torch.cat(preds), torch.cat(targets)

    mse = torch.mean((preds - targets) ** 2).item()
    ss_res = torch.sum((targets - preds) ** 2).item()
    ss_tot = torch.sum((targets - targets.mean()) ** 2).item()
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {"mse": mse, "r2": r2}


def predict(model, data_loader):
    device = next(model.parameters()).device
    model.eval()
    preds = []
    with torch.no_grad():
        for X_b, _ in data_loader:
            preds.append(model(X_b.to(device)).cpu())
    return torch.cat(preds).numpy()


def save_artifacts(model, history, metrics, output_dir=OUTPUT_DIR):
    os.makedirs(output_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(output_dir, "model.pth"))
    with open(os.path.join(output_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(output_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)
    print(f"Artifacts saved to {output_dir}")


def main():
    print("=" * 60)
    print("Wide & Deep – California Housing Regression")
    print("=" * 60)

    set_seed(42)
    device = get_device()
    print(f"Device: {device}")

    train_loader, val_loader = make_dataloaders()
    model = build_model(device)
    print(f"Model:\n{model}\n")

    history = train(model, train_loader, val_loader, epochs=60)

    train_metrics = evaluate(model, train_loader)
    val_metrics   = evaluate(model, val_loader)

    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)
    print(f"Train  MSE: {train_metrics['mse']:.6f}   R2: {train_metrics['r2']:.4f}")
    print(f"Val    MSE: {val_metrics['mse']:.6f}   R2: {val_metrics['r2']:.4f}")

    save_artifacts(model, history, {"train": train_metrics, "val": val_metrics})

    print("\nQUALITY CHECKS")
    passed = True

    ok = val_metrics["r2"] > 0.70
    print(f"  {'PASS' if ok else 'FAIL'}: Val R2 > 0.70  (got {val_metrics['r2']:.4f})")
    passed = passed and ok

    ok = val_metrics["mse"] < 0.35
    print(f"  {'PASS' if ok else 'FAIL'}: Val MSE < 0.35  (got {val_metrics['mse']:.6f})")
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
