import numpy as np
from sklearn.preprocessing import StandardScaler

WINDOW_SIZE = 50
STRIDE = 5   # overlap control


def build_window_dataset(sequences, labels, window_size=50, stride=10, fit_scaler=False, scaler=None):
    X, y = [], []

    for seq, label in zip(sequences, labels):
        if len(seq) < window_size:
            continue

        for i in range(0, len(seq) - window_size, stride):
            window = seq[i:i + window_size].copy()

            # 🔥 KEY FIX 1: per-window normalization
            mean = window.mean(axis=0, keepdims=True)
            std  = window.std(axis=0, keepdims=True) + 1e-6
            window = (window - mean) / std

            X.append(window)
            y.append(label)

    X = np.array(X)
    y = np.array(y)

    # 🔥 KEY FIX 2: fit scaler on normalized data ONLY
    if fit_scaler:
        scaler = StandardScaler()
        X_flat = X.reshape(-1, X.shape[-1])
        scaler.fit(X_flat)
    elif scaler is None:
        raise ValueError("Scaler must be provided if not fitting")

    X = scaler.transform(X.reshape(-1, X.shape[-1])).reshape(X.shape)

    return X, y, scaler