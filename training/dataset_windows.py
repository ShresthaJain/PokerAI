import torch
from torch.utils.data import Dataset
import numpy as np


def create_windows(seq, window_size=50, stride=25):
    windows = []

    for i in range(0, len(seq) - window_size + 1, stride):
        windows.append(seq[i:i + window_size])

    return windows


class WindowDataset(Dataset):
    def __init__(self, sequences, labels, window_size=50, stride=25):
        self.X = []
        self.y = []

        for seq, label in zip(sequences, labels):
            windows = create_windows(seq, window_size, stride)

            for w in windows:
                self.X.append(torch.tensor(w, dtype=torch.float32))
                self.y.append(label)

        self.y = torch.tensor(self.y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]