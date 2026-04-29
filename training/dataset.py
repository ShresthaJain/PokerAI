import numpy as np
from preprocessing.clean_csv import load_csv
import os

def create_windows(seq, window_size=50, stride=25):
    windows = []
    for i in range(0, len(seq) - window_size + 1, stride):
        windows.append(seq[i:i+window_size])
    return windows


def aggregate_features(seq):
    mean = seq.mean(axis=0)
    std = seq.std(axis=0)
    median = np.median(seq, axis=0)
    rng = seq.max(axis=0) - seq.min(axis=0)
    return np.concatenate([mean, std, median, rng])


def load_video_level_dataset(output_base):
    X_videos = []
    y_videos = []

    for label_name, label_val in [("Deceptive", 1), ("Truthful", 0)]:
        folder = os.path.join(output_base, label_name)

        for fname in sorted(os.listdir(folder)):
            if not fname.endswith(".csv"):
                continue

            path = os.path.join(folder, fname)
            seq = load_csv(path)

            if len(seq) < 60:
                continue

            windows = create_windows(seq)

            video_windows = []
            for w in windows:
                video_windows.append(aggregate_features(w))

            X_videos.append(np.array(video_windows))
            y_videos.append(label_val)

    return X_videos, np.array(y_videos)