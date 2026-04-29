import numpy as np
import torch
import torch.nn as nn
import joblib
import random

from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, roc_auc_score

from preprocessing.clean_csv import get_data
from preprocessing.pipeline import build_window_dataset
from models_face.lstm import LSTMClassifier

from sklearn.metrics import classification_report
from torch.utils.data import TensorDataset, DataLoader


# ---------------- SEED ----------------
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)

set_seed(42)


# ---------------- LOAD + SPLIT ----------------
sequences, labels, _ = get_data()
labels = np.array(labels)

idx = np.arange(len(sequences))
train_idx, val_idx = train_test_split(
    idx,
    test_size=0.2,
    stratify=labels,
    random_state=42
)

train_seqs = [sequences[i] for i in train_idx]
val_seqs   = [sequences[i] for i in val_idx]

train_labels = labels[train_idx]
val_labels   = labels[val_idx]


# ---------------- SHARED PIPELINE ----------------
X_train, y_train, scaler = build_window_dataset(
    train_seqs,
    train_labels,
    fit_scaler=True
)

X_val, y_val, _ = build_window_dataset(
    val_seqs,
    val_labels,
    scaler=scaler
)


# ---------------- DATA LOADERS ----------------
train_dataset = TensorDataset(
    torch.tensor(X_train, dtype=torch.float32),
    torch.tensor(y_train, dtype=torch.float32)
)

val_dataset = TensorDataset(
    torch.tensor(X_val, dtype=torch.float32),
    torch.tensor(y_val, dtype=torch.float32)
)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=32)


# ---------------- MODEL ----------------
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
input_size = X_train.shape[2]

model = LSTMClassifier(input_size=input_size).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
criterion = nn.BCEWithLogitsLoss()


# ---------------- TRAIN ----------------
best_f1 = 0
patience = 7
no_improve = 0

for epoch in range(60):
    model.train()
    total_loss = 0

    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)

        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    # -------- VALIDATION --------
    model.eval()
    all_probs, all_true = [], []

    with torch.no_grad():
        for xb, yb in val_loader:
            xb = xb.to(device)
            probs = torch.sigmoid(model(xb)).cpu().numpy()
            all_probs.extend(probs)
            all_true.extend(yb.numpy())

    all_probs = np.array(all_probs).flatten()
    all_true  = np.array(all_true)

    preds = all_probs > 0.5

    f1_val = f1_score(all_true, preds, zero_division=0)
    auc = roc_auc_score(all_true, all_probs)

    print(f"Epoch {epoch+1:02d} | Loss: {total_loss/len(train_loader):.4f} | F1: {f1_val:.4f} | AUC: {auc:.4f}")

    if f1_val > best_f1:
        best_f1 = f1_val
        no_improve = 0
        torch.save(model.state_dict(), "models/lstm_model.pt")
        print(f"✅ Saved best model (F1: {best_f1:.4f})")
    else:
        no_improve += 1
        if no_improve >= patience:
            print(f"⏹ Early stopping — best F1: {best_f1:.4f}")
            print(classification_report(all_true, preds, target_names=['Class 0', 'Class 1']))
        
            break


# ---------------- SAVE ----------------
joblib.dump(scaler, "models/lstm_scaler.pkl")