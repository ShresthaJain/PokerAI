# training/dataset_lstm.py
import torch
from torch.utils.data import Dataset
import numpy as np

def pad_or_truncate(seq, max_len):
    if len(seq) >= max_len:
        return seq[:max_len]
    pad = np.zeros((max_len - len(seq), seq.shape[1]))
    return np.vstack([seq, pad])


class VideoDataset(Dataset):
    def __init__(self, sequences, labels, max_len):
        self.X = [
            torch.tensor(pad_or_truncate(s, max_len), dtype=torch.float32)
            for s in sequences
        ]
        self.y = torch.tensor(labels, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]