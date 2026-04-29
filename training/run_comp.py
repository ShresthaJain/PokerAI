import numpy as np
import torch
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from preprocessing.clean_csv import get_data
from training.dataset_windows import create_windows
from models_face.lstm import LSTMClassifier
from preprocessing.pipeline import build_window_dataset

# ---------------- SEED ----------------
import random
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)

set_seed(42)

# ---------------- LOAD DATA ----------------
sequences, labels, _ = get_data()
labels = np.array(labels)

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

# ---------------- LOAD SCALER ----------------
scaler = joblib.load("models/lstm_scaler.pkl")

# ---------------- BUILD DATA (SAME PIPELINE AS TRAINING) ----------------
# build ONCE
X_val, y_val, _ = build_window_dataset(
    val_seqs,
    val_labels,
    scaler=scaler,
    flatten=False
)

X_val_flat = X_val.reshape(X_val.shape[0], -1)
y_val_flat = y_val
y_val_lstm = y_val

X_train_flat, y_train_flat, _ = build_window_dataset(
    train_seqs,
    train_labels,
    scaler=scaler,
    flatten=True
)
# ---------------- LOGISTIC REGRESSION ----------------
lr_pipe  = joblib.load("models/logreg.pkl")
lr_preds = lr_pipe.predict(X_val_flat)

# ---------------- LSTM ----------------
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

lstm_model = LSTMClassifier(input_size=X_val.shape[2], hidden_size=32, dropout=0.2).to(device)
lstm_model.load_state_dict(torch.load("models/lstm_model.pt", map_location=device))
lstm_model.eval()

X_tensor = torch.tensor(X_val, dtype=torch.float32).to(device)

with torch.no_grad():
    probs = torch.sigmoid(lstm_model(X_tensor)).cpu().numpy().flatten()

print("\nLSTM DEBUG:")
print("min:", probs.min(), "max:", probs.max(), "mean:", probs.mean())


# ---------------- DEBUG PROBS ----------------

print("\n--- LSTM Probability Debug ---")
print("min:", probs.min())
print("max:", probs.max())
print("mean:", probs.mean())
print("sample:", probs[:10])

# ---------------- THRESHOLD ----------------
threshold = 0.3   # try 0.3 if needed
lstm_preds = (probs > threshold).astype(int)

# ---------------- RANDOM BASELINE ----------------
dummy = DummyClassifier(strategy='stratified', random_state=42)
dummy.fit(X_train_flat, y_train_flat)
random_preds = dummy.predict(X_val_flat)

# ---------------- EVALUATION ----------------
models = {
    'Logistic Regression': (lr_preds, y_val_flat),
    'LSTM':                (lstm_preds, y_val_lstm),
    'Random (Baseline)':   (random_preds, y_val_flat),
}

for name, (preds, y_true) in models.items():
    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"{'='*50}")
    print(classification_report(
        y_true,
        preds,
        target_names=['Truthful', 'Deceptive'],
        zero_division=0
    ))

print("\n=== PROBABILITY ANALYSIS ===")
print("min:", probs.min())
print("max:", probs.max())
print("mean:", probs.mean())
print("std:", probs.std())

print("\nquantiles:")
print(np.quantile(probs, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]))

# ---------------- CONFUSION MATRICES ----------------
# fig, axes = plt.subplots(1, 3, figsize=(16, 4))

# for ax, (name, (preds, y_true)) in zip(axes, models.items()):
#     cm = confusion_matrix(y_true, preds)
#     sns.heatmap(
#         cm,
#         annot=True,
#         fmt='d',
#         cmap='Blues',
#         ax=ax,
#         xticklabels=['Truthful', 'Deceptive'],
#         yticklabels=['Truthful', 'Deceptive']
#     )
#     ax.set_title(name)
#     ax.set_ylabel('Actual')
#     ax.set_xlabel('Predicted')

# plt.suptitle('Confusion Matrix Comparison', fontsize=14, fontweight='bold')
# plt.tight_layout()
# plt.savefig('confusion_matrices.png', dpi=150, bbox_inches='tight')
# plt.show()