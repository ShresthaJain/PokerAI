import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

def evaluate_binary(y_true, y_prob, threshold=0.5):
    """
    y_true: 0/1 labels
    y_prob: probability of class 1 (truth)
    """

    y_pred = (np.array(y_prob) >= threshold).astype(int)

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "auc": roc_auc_score(y_true, y_prob)
    }