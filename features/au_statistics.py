import numpy as np

def compute_au_stats(window):
    # assume columns are AU intensities
    mean = np.mean(window, axis=0)
    std = np.std(window, axis=0)
    maxv = np.max(window, axis=0)

    return np.concatenate([mean, std, maxv])