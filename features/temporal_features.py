import numpy as np

def au_spike_score(window):
    diff = np.diff(window, axis=0)
    return np.max(np.abs(diff), axis=0)

def au_variability(window):
    return np.var(window, axis=0)

def facial_asymmetry(left_au, right_au):
    return np.abs(left_au - right_au)