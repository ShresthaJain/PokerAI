# training/train_lstm.py

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, roc_auc_score

from preprocessing.clean_csv import get_data
from models_face.lstm import LSTMClassifier
from training.dataset_lstm import VideoDataset


# ---------------- LOAD DATA ----------------
sequences, labels, _ = get_data()
labels = np.array(labels)


# ---------------- SPLIT BY VIDEO ----------------
idx = np.arange(len(sequences))

train_idx, val_idx = train_test_split(
    idx, test_size=0.2, stratify=labels, random_state=42
)

train_seqs = [sequences[i] for i in train_idx]
val_seqs   = [sequences[i] for i in val_idx]

train_labels = labels[train_idx]
val_labels   = labels[val_idx]


# ---------------- SCALING (NO LEAKAGE) ----------------
scaler = StandardScaler()
scaler.fit(np.vstack(train_seqs))

train_seqs = [scaler.transform(s) for s in train_seqs]
val_seqs   = [scaler.transform(s) for s in val_seqs]


# ---------------- DATASET ----------------
MAX_LEN = 150

train_ds = VideoDataset(train_seqs, train_labels, MAX_LEN)
val_ds   = VideoDataset(val_seqs, val_labels, MAX_LEN)

train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)
val_loader   = DataLoader(val_ds, batch_size=8)


# ---------------- MODEL ----------------
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

input_size = sequences[0].shape[1]
model = LSTMClassifier(input_size=input_size).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
criterion = nn.BCEWithLogitsLoss()


# ---------------- TRAIN ----------------
for epoch in range(30):
    model.train()

    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)

        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()

    # ---------------- EVAL ----------------
    model.eval()
    correct, total = 0, 0

    all_preds, all_true = [], []

    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)

            probs = torch.sigmoid(model(xb))
            preds = (probs > 0.5).float()

            correct += (preds == yb).sum().item()
            total += len(yb)

            all_preds.extend(probs.cpu().numpy())
            all_true.extend(yb.cpu().numpy())

    print(f"Epoch {epoch+1:02d} | Val Acc: {correct/total:.3f}")
    print("F1:", f1_score(all_true, np.array(all_preds) > 0.5))
    print("AUC:", roc_auc_score(all_true, all_preds))