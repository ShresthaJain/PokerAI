import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, roc_auc_score
import joblib

from preprocessing.clean_csv import get_data
from models_face.lstm import LSTMClassifier   # adjust path
from training.dataset_windows import WindowDataset   # adjust path
from sklearn.model_selection import train_test_split


def sliding_windows():
    sequences, labels, _ = get_data()
    labels = np.array(labels)


    # SPLIT FIRST (important)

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

    # -------- USE SHARED PIPELINE --------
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