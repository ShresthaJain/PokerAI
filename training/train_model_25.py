from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
import numpy as np
import joblib

from preprocessing.clean_csv import get_data
from training.dataset_windows import create_windows  # reuse the same function


def train_model():
    sequences, labels, _ = get_data()
    labels = np.array(labels)

    # ---------------- SPLIT BY VIDEO (same as LSTM) ----------------
    idx = np.arange(len(sequences))
    train_idx, val_idx = train_test_split(
        idx,
        test_size=0.2,
        stratify=labels,
        random_state=42          
    )

    train_seqs   = [sequences[i] for i in train_idx]
    val_seqs     = [sequences[i] for i in val_idx]
    train_labels = labels[train_idx]
    val_labels   = labels[val_idx]

    # ---------------- WINDOW (same params as LSTM) ----------------
    window_size = 50
    stride      = 25

    X_train, y_train = [], []
    for seq, label in zip(train_seqs, train_labels):
        windows = create_windows(seq, window_size, stride)
        for w in windows:
            X_train.append(w.reshape(-1))          # flatten: (50, n_features) → (50*n_features,)
            y_train.append(label)

    X_val, y_val = [], []
    for seq, label in zip(val_seqs, val_labels):
        windows = create_windows(seq, window_size, stride)
        for w in windows:
            X_val.append(w.reshape(-1))
            y_val.append(label)

    X_train = np.array(X_train)
    X_val   = np.array(X_val)
    y_train = np.array(y_train)
    y_val   = np.array(y_val)

    print(f"Train windows: {X_train.shape}, Val windows: {X_val.shape}")

    # ---------------- TRAIN ----------------
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(max_iter=1000, C=0.1))
    ])

    pipe.fit(X_train, y_train)

    acc = pipe.score(X_val, y_val)
    print(f"\nWindow-level val accuracy: {acc:.3f}")

    return pipe


if __name__ == "__main__":
    pipe = train_model()
    joblib.dump(pipe, "models/logreg.pkl")