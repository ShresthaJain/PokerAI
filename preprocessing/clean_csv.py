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

# ── CONFIG ─────────────────────────────────────────────────────────────────────

OUTPUT_BASE = "/Users/shres/Desktop/Junior year/Semester 2/CS 4641/Project_code/datasets/Real-life_Deception_Detection_2016/outputs"

AU_COLS   = [f"AU{n:02d}_r" for n in [1,2,4,5,6,7,9,10,12,14,15,17,20,23,25,26,45]]
POSE_COLS = ["pose_Rx", "pose_Ry", "pose_Rz"]
GAZE_COLS = ["gaze_angle_x", "gaze_angle_y"]
FEATURE_COLS = AU_COLS + POSE_COLS + GAZE_COLS

MAX_LEN = 500

# ── LOAD + PREPROCESS ──────────────────────────────────────────────────────────

def load_csv(csv_path):
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    # 1. Keep only successfully tracked frames
    df = df[df["success"] == 1]

    # 2. Select features
    df = df[FEATURE_COLS].copy()

    # 3. Drop frames where ANY feature is NaN
    df = df.dropna()

    # 4. Clip AU values to valid range [0, 5]
    for col in AU_COLS:
        df[col] = df[col].clip(0, 5)

    return df.values  # shape: (n_frames, n_features)

def load_dataset(output_base):
    sequences, labels, names = [], [], []
    for label_name, label_val in [("Deceptive", 1), ("Truthful", 0)]:
        folder = os.path.join(output_base, label_name)
        if not os.path.exists(folder):
            print(f"Warning: folder not found: {folder}")
            continue
        for fname in sorted(os.listdir(folder)):
            if fname.endswith(".csv"):
                path = os.path.join(folder, fname)
                try:
                    seq = load_csv(path)
                    if len(seq) > 10:
                        sequences.append(seq)
                        labels.append(label_val)
                        names.append(fname)
                    else:
                        print(f"Skipping {fname}: too few valid frames ({len(seq)})")
                except Exception as e:
                    print(f"Skipping {fname}: {e}")

    return sequences, np.array(labels), names

sequences, labels, names = load_dataset(OUTPUT_BASE)

# ── SANITY CHECKS ──────────────────────────────────────────────────────────────

print(f"\nDataset summary:")
print(f"  Total videos:  {len(sequences)}")
print(f"  Deceptive:     {labels.sum()}")
print(f"  Truthful:      {(labels==0).sum()}")
print(f"  Median frames: {np.median([len(s) for s in sequences]):.0f}")
print(f"  Min frames:    {min(len(s) for s in sequences)}")
print(f"  Max frames:    {max(len(s) for s in sequences)}")

# Check for any remaining NaNs
nan_count = sum(np.isnan(s).any() for s in sequences)
print(f"  Sequences with NaNs: {nan_count}")

# ── AGGREGATE FEATURES FOR LOGISTIC REGRESSION ────────────────────────────────

def aggregate_features(seq):
    mean   = seq.mean(axis=0)
    std    = seq.std(axis=0)
    # Add median and range for robustness
    median = np.median(seq, axis=0)
    rng    = seq.max(axis=0) - seq.min(axis=0)
    return np.concatenate([mean, std, median, rng])

X = np.array([aggregate_features(s) for s in sequences])
y = labels

def get_data():
    return sequences, labels, names