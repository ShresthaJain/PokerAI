import numpy as np
from au_statistics import compute_au_stats
from temporal_features import au_spike_score, au_variability

def build_features(windows):
    X = []

    for w in windows:
        f1 = compute_au_stats(w)
        f2 = au_spike_score(w)
        f3 = au_variability(w)

        X.append(np.concatenate([f1, f2, f3]))

    return np.array(X)