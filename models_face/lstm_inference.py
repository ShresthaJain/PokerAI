import numpy as np
import torch
import joblib
from models_face.lstm import LSTMClassifier

class LSTMInference:
    def __init__(self, model_path, scaler_path, input_size, device=None):
        self.device = device or torch.device("mps" if torch.backends.mps.is_available() else "cpu")

        # load scaler
        self.scaler = joblib.load(scaler_path)

        # load model
        self.model = LSTMClassifier(input_size=input_size).to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()

    def predict(self, window_sequence):
        """
        window_sequence: shape (T, F)
        """

        x = np.array(window_sequence)

        # SCALE using training scaler
        x = self.scaler.transform(x)

        # reshape for LSTM
        x = torch.tensor(x, dtype=torch.float32)
        x = x.unsqueeze(0).to(self.device)  # (1, T, F)

        with torch.no_grad():
            logit = self.model(x)
            prob = torch.sigmoid(logit).item()

        pred = int(prob > 0.5)
        return pred, prob