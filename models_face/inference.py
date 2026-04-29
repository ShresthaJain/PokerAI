# models/inference.py

import random
import numpy as np

class ModelManager:
    def __init__(self, random_model, logreg_model, lstm_model):
        self.random_model = random_model
        self.logreg_model = logreg_model
        self.lstm_model = lstm_model

    # ---- RANDOM MODEL (20%) ----
    def predict_random(self):
        pred = random.choice([0, 1])
        prob = 0.5
        return pred, prob

    # ---- LOGISTIC REGRESSION (40%) ----
    def predict_logreg(self, window_features):
        x = np.array(window_features).flatten().reshape(1, -1)
        prob = self.logreg_model.predict_proba(x)[0][1]
        pred = int(prob > 0.5)
        return pred, prob

    # ---- LSTM (40%) ----
    def predict_lstm(self, window_features):
        x = np.array(window_features)

        # reshape for LSTM: (1, timesteps, features)
        x = x.reshape(1, x.shape[0], x.shape[1])

        prob = self.lstm_model.predict(x)[0][0]
        pred = int(prob > 0.5)
        return pred, prob


# ---- MODEL SELECTION RULE (20/40/40) ----
def choose_model():
    r = random.random()
    if r < 0.2:
        return "random"
    elif r < 0.6:
        return "logreg"
    else:
        return "lstm"