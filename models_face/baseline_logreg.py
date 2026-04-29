import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from preprocessing.clean_csv import get_data, aggregate_features


def train_model():
    sequences, labels, _ = get_data()   # ← move inside function

    X = np.array([aggregate_features(s) for s in sequences])
    y = labels

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(max_iter=1000, C=0.1))
    ])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    lr_scores = []

    for fold, (train_idx, val_idx) in enumerate(cv.split(X, y)):
        pipe.fit(X[train_idx], y[train_idx])
        preds = pipe.predict(X[val_idx])

        acc = accuracy_score(y[val_idx], preds)
        lr_scores.append(acc)

        print(f"Fold {fold+1} accuracy: {acc:.3f}")

    print(f"\nLogistic Regression CV Accuracy: {np.mean(lr_scores):.3f} ± {np.std(lr_scores):.3f}")

    return pipe