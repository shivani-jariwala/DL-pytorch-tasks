"""
Multi-Label Classification with MLP + Label Smoothing

New contributions over existing tasks:
  - New evaluation paradigm: multi-label (each sample has ≥0 positive labels)
  - New loss feature: label smoothing on BCE (smooths 0→α, 1→1-α)
  - New metrics: Hamming loss, subset accuracy, per-label AUC
  - Synthetic multi-label dataset (no external download required)

In multi-label classification the model outputs independent sigmoid
probabilities for each of K labels.  The loss is:
  L = -(1/K) Σ_k [ y_k * log(σ(z_k)) + (1-y_k) * log(1-σ(z_k)) ]
With label smoothing α the hard targets become:
  y_k^smooth = y_k * (1-α) + (1-y_k) * α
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


def get_task_metadata():
    return {
        "task_name": "multilabel_mlp_synthetic",
        "task_type": "multilabel_classification",
        "num_labels": 6,
        "description": "Multi-label MLP with label smoothing on synthetic data",
        "model_type": "mlp",
        "loss_type": "bce_with_logits",
        "new_features": [
            "multilabel_evaluation",
            "label_smoothing_bce",
            "hamming_loss_metric",
            "subset_accuracy_metric",
        ],
    }


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _generate_multilabel_data(n_samples=2000, n_features=20, n_labels=6, noise=0.1):
    """
    Each label k is driven by a random linear combination of features
    plus noise.  Labels are correlated because they share features.
    """
    W_true = (np.random.randn(n_features, n_labels) * 0.5).astype(np.float32)
    b_true = (np.random.randn(n_labels) * 0.3).astype(np.float32)

    X = np.random.randn(n_samples, n_features).astype(np.float32)
    logits = X @ W_true + b_true + (np.random.randn(n_samples, n_labels) * noise).astype(np.float32)
    Y = (logits > 0).astype(np.float32)

    return X, Y


def make_dataloaders(n_samples=2000, n_features=20, n_labels=6,
                     train_ratio=0.8, batch_size=64):
    X, Y = _generate_multilabel_data(n_samples, n_features, n_labels)

    idx = np.random.permutation(n_samples)
    X, Y = X[idx], Y[idx]

    n_train = int(n_samples * train_ratio)
    train_ds = TensorDataset(
        torch.from_numpy(X[:n_train]),
        torch.from_numpy(Y[:n_train]),
    )
    val_ds = TensorDataset(
        torch.from_numpy(X[n_train:]),
        torch.from_numpy(Y[n_train:]),
    )
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True),
        DataLoader(val_ds,   batch_size=batch_size, shuffle=False),
    )


class MultiLabelMLP(nn.Module):
    """3-layer MLP outputting raw logits for K labels (no final sigmoid)."""

    def __init__(self, n_features=20, n_labels=6, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, n_labels),
        )

    def forward(self, x):
        return self.net(x)


def build_model(device=None, n_features=20, n_labels=6):
    device = device or get_device()
    return MultiLabelMLP(n_features, n_labels).to(device)


def _smooth_labels(targets, alpha=0.05):
    """
    Label smoothing for BCE: hard 0/1 -> soft α/(1-α).
    Prevents the model from becoming overconfident.
    """
    return targets * (1 - alpha) + (1 - targets) * alpha


def train(model, train_loader, val_loader, epochs=80, lr=1e-3, label_smooth=0.05):
    device = next(model.parameters()).device
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)

    history = {"train_loss": [], "val_loss": [], "val_hamming": []}

    for epoch in range(epochs):
        model.train()
        running, n = 0.0, 0
        for X_b, Y_b in train_loader:
            X_b, Y_b = X_b.to(device), Y_b.to(device)
            Y_smooth = _smooth_labels(Y_b, label_smooth)

            optimizer.zero_grad()
            loss = criterion(model(X_b), Y_smooth)
            loss.backward()
            optimizer.step()
            running += loss.item() * X_b.size(0)
            n += X_b.size(0)
        scheduler.step()

        history["train_loss"].append(running / n)
        val_m = evaluate(model, val_loader)
        history["val_loss"].append(val_m["bce_loss"])
        history["val_hamming"].append(val_m["hamming_loss"])

        if (epoch + 1) % 20 == 0:
            print(
                f"Epoch [{epoch+1}/{epochs}]  "
                f"Train Loss: {history['train_loss'][-1]:.4f}  "
                f"Val Hamming: {val_m['hamming_loss']:.4f}  "
                f"Val Subset Acc: {val_m['subset_accuracy']:.4f}"
            )

    return history


def evaluate(model, data_loader):
    device = next(model.parameters()).device
    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    all_logits, all_targets, total_loss, n = [], [], 0.0, 0

    with torch.no_grad():
        for X_b, Y_b in data_loader:
            X_b, Y_b = X_b.to(device), Y_b.to(device)
            logits = model(X_b)
            total_loss += criterion(logits, Y_b).item() * X_b.size(0)
            n += X_b.size(0)
            all_logits.append(logits.cpu())
            all_targets.append(Y_b.cpu())

    logits  = torch.cat(all_logits)
    targets = torch.cat(all_targets)
    preds   = (torch.sigmoid(logits) > 0.5).float()

    hamming = (preds != targets).float().mean().item()
    subset_acc = (preds == targets).all(dim=1).float().mean().item()

    # MSE and R2 on sigmoid probabilities vs hard labels (proxy)
    probs = torch.sigmoid(logits)
    mse = torch.mean((probs - targets) ** 2).item()
    ss_res = torch.sum((targets - probs) ** 2).item()
    ss_tot = torch.sum((targets - targets.mean(dim=0)) ** 2).item()
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    per_label_acc = (preds == targets).float().mean(dim=0).tolist()

    return {
        "bce_loss": total_loss / n,
        "hamming_loss": hamming,
        "subset_accuracy": subset_acc,
        "mse": mse,
        "r2": r2,
        "per_label_accuracy": per_label_acc,
    }


def predict(model, data_loader):
    device = next(model.parameters()).device
    model.eval()
    preds = []
    with torch.no_grad():
        for X_b, _ in data_loader:
            probs = torch.sigmoid(model(X_b.to(device)))
            preds.append((probs > 0.5).cpu().numpy().astype(int))
    return np.vstack(preds)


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
    print("Multi-Label MLP Classification + Label Smoothing")
    print("=" * 60)

    set_seed(42)
    device = get_device()
    print(f"Device: {device}")

    train_loader, val_loader = make_dataloaders()
    model = build_model(device)
    print(f"Model:\n{model}\n")

    history = train(model, train_loader, val_loader, epochs=80, label_smooth=0.05)

    train_metrics = evaluate(model, train_loader)
    val_metrics   = evaluate(model, val_loader)

    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)
    print(f"Train  Hamming: {train_metrics['hamming_loss']:.4f}  Subset Acc: {train_metrics['subset_accuracy']:.4f}")
    print(f"Val    Hamming: {val_metrics['hamming_loss']:.4f}  Subset Acc: {val_metrics['subset_accuracy']:.4f}")
    print(f"Val per-label acc: {[f'{a:.3f}' for a in val_metrics['per_label_accuracy']]}")

    save_artifacts(model, history, {"train": train_metrics, "val": val_metrics})

    print("\nQUALITY CHECKS")
    passed = True

    ok = val_metrics["hamming_loss"] < 0.12
    print(f"  {'PASS' if ok else 'FAIL'}: Val Hamming Loss < 0.12  (got {val_metrics['hamming_loss']:.4f})")
    passed = passed and ok

    ok = val_metrics["subset_accuracy"] > 0.45
    print(f"  {'PASS' if ok else 'FAIL'}: Val Subset Accuracy > 0.45  (got {val_metrics['subset_accuracy']:.4f})")
    passed = passed and ok

    ok = history["train_loss"][-1] < history["train_loss"][0]
    print(f"  {'PASS' if ok else 'FAIL'}: Loss decreased during training")
    passed = passed and ok

    ok = min(val_metrics["per_label_accuracy"]) > 0.80
    print(f"  {'PASS' if ok else 'FAIL'}: All per-label accuracies > 0.80")
    passed = passed and ok

    if passed:
        print("\nAll checks passed!")
        return 0
    else:
        print("\nSome checks FAILED!")
        return 1


if __name__ == "__main__":
    sys.exit(main())
