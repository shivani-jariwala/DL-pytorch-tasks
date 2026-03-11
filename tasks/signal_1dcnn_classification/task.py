"""
1-D CNN Classification of Synthetic Waveform Signals

New contributions over existing tasks:
  - New dataset TYPE: 1-D synthetic signals (square, sawtooth, sine, chirp)
  - New architecture: Conv1d-based classifier (no existing 1-D CNN task)
  - Training feature: BatchNorm1d for stable 1-D conv training

Each signal is a 1-D vector of length 200 belonging to one of 4 classes.
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, f1_score

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Protocol functions
# ---------------------------------------------------------------------------

def get_task_metadata():
    return {
        "task_name": "signal_1dcnn_classification",
        "task_type": "classification",
        "num_classes": 4,
        "signal_length": 200,
        "description": "1D CNN classifier on synthetic waveform signals",
        "model_type": "cnn_1d",
        "loss_type": "cross_entropy",
        "new_features": ["1d_signal_dataset", "conv1d_architecture", "batchnorm1d"],
    }


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _generate_signals(n_per_class=400, length=200, noise_std=0.15):
    """
    4 waveform classes:
      0 – sine wave   (random freq)
      1 – square wave  (random freq)
      2 – sawtooth     (random freq)
      3 – chirp        (freq sweeps linearly)
    """
    t = np.linspace(0, 1, length)
    signals, labels = [], []

    for _ in range(n_per_class):
        freq = np.random.uniform(2, 8)

        # Sine
        s = np.sin(2 * np.pi * freq * t)
        signals.append(s + np.random.randn(length) * noise_std)
        labels.append(0)

        # Square
        s = np.sign(np.sin(2 * np.pi * freq * t))
        signals.append(s + np.random.randn(length) * noise_std)
        labels.append(1)

        # Sawtooth
        s = 2 * (t * freq - np.floor(0.5 + t * freq))
        signals.append(s + np.random.randn(length) * noise_std)
        labels.append(2)

        # Chirp (frequency sweeps from freq to 3*freq)
        phase = 2 * np.pi * (freq * t + (3 * freq - freq) / 2 * t ** 2)
        s = np.sin(phase)
        signals.append(s + np.random.randn(length) * noise_std)
        labels.append(3)

    return np.array(signals, dtype=np.float32), np.array(labels, dtype=np.int64)


def make_dataloaders(n_per_class=400, length=200, train_ratio=0.8, batch_size=64):
    """Create train/val DataLoaders of synthetic 1-D signals."""
    X, y = _generate_signals(n_per_class=n_per_class, length=length)

    idx = np.random.permutation(len(X))
    X, y = X[idx], y[idx]

    # Conv1d expects (batch, channels, length) — add channel dim
    X_t = torch.from_numpy(X).unsqueeze(1)   # (N, 1, length)
    y_t = torch.from_numpy(y)

    n_train = int(len(X_t) * train_ratio)
    train_ds = TensorDataset(X_t[:n_train], y_t[:n_train])
    val_ds   = TensorDataset(X_t[n_train:], y_t[n_train:])

    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True),
        DataLoader(val_ds,   batch_size=batch_size, shuffle=False),
    )


class Signal1DCNN(nn.Module):
    """
    3-block Conv1d network:
      Conv1d -> BatchNorm1d -> ReLU -> MaxPool1d   (×3)
      then AdaptiveAvgPool1d -> FC -> softmax (via CrossEntropyLoss)
    """

    def __init__(self, num_classes=4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),              # -> (batch, 128, 1)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(device=None, num_classes=4):
    device = device or get_device()
    return Signal1DCNN(num_classes=num_classes).to(device)


def train(model, train_loader, val_loader, epochs=40, lr=1e-3):
    device = next(model.parameters()).device
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {"train_loss": [], "val_loss": [], "val_acc": []}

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
        history["val_loss"].append(val_m["loss"])
        history["val_acc"].append(val_m["accuracy"])

        if (epoch + 1) % 10 == 0:
            print(
                f"Epoch [{epoch+1}/{epochs}]  "
                f"Train Loss: {history['train_loss'][-1]:.4f}  "
                f"Val Acc: {val_m['accuracy']:.4f}  "
                f"Val F1: {val_m['macro_f1']:.4f}"
            )

    return history


def evaluate(model, data_loader):
    device = next(model.parameters()).device
    model.eval()
    criterion = nn.CrossEntropyLoss()
    preds_all, targets_all, total_loss, n = [], [], 0.0, 0

    with torch.no_grad():
        for X_b, y_b in data_loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            logits = model(X_b)
            total_loss += criterion(logits, y_b).item() * X_b.size(0)
            n += X_b.size(0)
            preds_all.extend(logits.argmax(1).cpu().numpy())
            targets_all.extend(y_b.cpu().numpy())

    acc = accuracy_score(targets_all, preds_all)
    f1  = f1_score(targets_all, preds_all, average="macro")
    mse = total_loss / n  # proxy (CE loss)

    ss_res = np.sum((np.array(targets_all) - np.array(preds_all)) ** 2)
    ss_tot = np.sum((np.array(targets_all) - np.mean(targets_all)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    return {"loss": total_loss / n, "mse": mse, "r2": r2, "accuracy": acc, "macro_f1": f1}


def predict(model, data_loader):
    device = next(model.parameters()).device
    model.eval()
    preds = []
    with torch.no_grad():
        for X_b, _ in data_loader:
            preds.extend(model(X_b.to(device)).argmax(1).cpu().numpy())
    return np.array(preds)


def save_artifacts(model, history, metrics, output_dir=OUTPUT_DIR):
    os.makedirs(output_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(output_dir, "model.pth"))
    with open(os.path.join(output_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(output_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)
    print(f"Artifacts saved to {output_dir}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("1-D CNN Signal Classification")
    print("=" * 60)

    set_seed(42)
    device = get_device()
    print(f"Device: {device}")

    train_loader, val_loader = make_dataloaders()
    model = build_model(device)
    print(f"Model:\n{model}\n")

    history = train(model, train_loader, val_loader, epochs=40)

    train_metrics = evaluate(model, train_loader)
    val_metrics   = evaluate(model, val_loader)

    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)
    print(f"Train  Acc: {train_metrics['accuracy']:.4f}  F1: {train_metrics['macro_f1']:.4f}")
    print(f"Val    Acc: {val_metrics['accuracy']:.4f}  F1: {val_metrics['macro_f1']:.4f}")

    save_artifacts(model, history, {"train": train_metrics, "val": val_metrics})

    print("\nQUALITY CHECKS")
    passed = True

    ok = val_metrics["accuracy"] > 0.92
    print(f"  {'PASS' if ok else 'FAIL'}: Val Accuracy > 0.92  (got {val_metrics['accuracy']:.4f})")
    passed = passed and ok

    ok = val_metrics["macro_f1"] > 0.90
    print(f"  {'PASS' if ok else 'FAIL'}: Val Macro-F1 > 0.90  (got {val_metrics['macro_f1']:.4f})")
    passed = passed and ok

    gap = abs(train_metrics["accuracy"] - val_metrics["accuracy"])
    ok = gap < 0.05
    print(f"  {'PASS' if ok else 'FAIL'}: Accuracy gap < 0.05  (got {gap:.4f})")
    passed = passed and ok

    if passed:
        print("\nAll checks passed!")
        return 0
    else:
        print("\nSome checks FAILED!")
        return 1


if __name__ == "__main__":
    sys.exit(main())
