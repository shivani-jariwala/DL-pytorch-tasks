# DL PyTorch Tasks

Four new tasks added to the CoderGym MLtasks collection, following the `pytorch_task_v1` protocol.

## Tasks

| Task ID | Description | Dataset | Architecture |
|---------|-------------|---------|-------------|
| `ts_lstm_sinewave` | Time-series forecasting | Synthetic sine+cosine wave (sliding window) | 2-layer LSTM |
| `signal_1dcnn_classification` | Waveform classification (4 classes) | Synthetic 1D signals (sine, square, sawtooth, chirp) | Conv1d + BatchNorm1d |
| `widedeep_wine_regression` | Housing price regression | California Housing (sklearn) | Wide & Deep (linear + MLP) |
| `multilabel_mlp_synthetic` | Multi-label classification | Synthetic correlated binary labels | MLP with BCEWithLogitsLoss |

## How to run

Each task is a single self-contained script:

```
python tasks/<task_id>/task.py
```

Exits with code 0 if all quality checks pass, non-zero otherwise.

## Dependencies

- Python 3.9+
- PyTorch
- NumPy
- scikit-learn
