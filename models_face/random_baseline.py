import random
import numpy as np

class RandomBaseline:
    def predict(self, X):
        return np.random.choice([0, 1], size=len(X))

    def predict_proba(self, X):
        return np.full((len(X), 2), 0.5)