import numpy as np
import torch


def predict_video_window_lstm(model, windows, device="cpu"):
    model.eval()

    probs = []

    with torch.no_grad():
        for w in windows:
            x = torch.tensor(w, dtype=torch.float32).unsqueeze(0).to(device)
            p = torch.sigmoid(model(x)).item()
            probs.append(p)

    video_prob = np.mean(probs)

    label = "Truth" if video_prob > 0.5 else "Lie"
    confidence = max(video_prob, 1 - video_prob)

    return {
        "prediction": label,
        "confidence": float(confidence),
        "truth_probability": float(video_prob)
    }