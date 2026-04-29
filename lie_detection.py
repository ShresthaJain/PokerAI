import cv2
import numpy as np
import torch
import joblib
import time
from collections import deque
from pathlib import Path

from models_face.lstm import LSTMClassifier
import subprocess
import threading
import numpy as np
from collections import deque

class OpenFaceStream:
    def __init__(self, openface_bin, cam_index=0):
        self.cam_index = cam_index

        self.process = subprocess.Popen(
            [
                openface_bin,
                "-device", str(cam_index),
                "-aus",
                "-pose",
                "-gaze",
                "-2Dfp"
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1
        )

        self.buffer = deque(maxlen=200)
        self.lock = threading.Lock()
        self.running = True

        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

    def _parse_line(self, line):
        """
        OpenFace stdout is CSV-like per frame.
        We extract only numeric features safely.
        """

        try:
            parts = line.strip().split(",")

            # OpenFace sometimes emits headers → skip
            if len(parts) < 10:
                return None

            vals = []

            for p in parts:
                try:
                    vals.append(float(p))
                except:
                    continue

            return np.array(vals, dtype=np.float32)

        except:
            return None

    def _reader(self):
        while self.running:
            line = self.process.stdout.readline()
            if not line:
                continue

            feat = self._parse_line(line)
            if feat is not None:
                with self.lock:
                    self.buffer.append(feat)

    def get_latest_window(self, size):
        with self.lock:
            if len(self.buffer) < size:
                return None
            return np.array(list(self.buffer)[-size:])

    def stop(self):
        self.running = False
        if self.process:
            self.process.terminate()

# ── CONFIG ────────────────────────────────────────────────────────────────
MODEL_PATH  = "/Users/shres/Desktop/Junior year/Semester 2/CS 4641/Project_code/models_face/lstm_model.pt"
SCALER_PATH = "/Users/shres/Desktop/Junior year/Semester 2/CS 4641/Project_code/models_face/lstm_scaler.pkl"

CAM_INDEX = 0          # FIXED camera (no ffmpeg guessing)
WINDOW_SIZE = 50
THRESHOLD = 0.5

AU_LIST = [1,2,4,5,6,7,9,10,12,14,15,17,20,23,25,26,45]

FEATURE_ORDER = (
    ["pose_Rx", "pose_Ry", "pose_Rz"] +
    [f"AU{n:02d}_r" for n in AU_LIST] +
    ["gaze_angle_x", "gaze_angle_y"]
)

INPUT_SIZE = len(FEATURE_ORDER)

# ── MODEL ────────────────────────────────────────────────────────────────
scaler = joblib.load(SCALER_PATH)

model = LSTMClassifier(input_size=INPUT_SIZE)
ckpt = torch.load(MODEL_PATH, map_location="cpu")

if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
    model.load_state_dict(ckpt["model_state_dict"])
    threshold = ckpt.get("threshold", THRESHOLD)
else:
    model.load_state_dict(ckpt)
    threshold = THRESHOLD

model.eval()
print("✅ Model loaded")

# ── FEATURE BUFFER ───────────────────────────────────────────────────────
buffer = deque(maxlen=WINDOW_SIZE)
prob_smooth = deque(maxlen=10)

# ── PLACEHOLDER FEATURE EXTRACTOR ────────────────────────────────────────
# IMPORTANT: replace this with REAL OpenFace or MediaPipe extraction
def extract_features(frame):
    """
    TEMP MOCK FUNCTION
    Replace with:
        - OpenFace streaming
        - or MediaPipe FaceMesh
    """
    # fake stable features just for pipeline correctness
    return np.random.randn(INPUT_SIZE).astype(np.float32)

# ── INFERENCE ────────────────────────────────────────────────────────────
def infer(window):
    arr = np.array(window)
    N, F = arr.shape

    scaled = scaler.transform(arr.reshape(-1, F)).reshape(N, F)
    x = torch.tensor(scaled, dtype=torch.float32).unsqueeze(0)

    with torch.no_grad():
        logit = model(x).item()

    prob = torch.sigmoid(torch.tensor(logit)).item()

    prob_smooth.append(prob)
    prob = float(np.mean(prob_smooth))

    pred = 1 if prob > threshold else 0
    return pred, prob

class InferenceEngine:
    def __init__(self, model, scaler, threshold):
        self.model = model
        self.scaler = scaler
        self.threshold = threshold
        self.smooth = deque(maxlen=10)

    def predict(self, window):
        N, F = window.shape

        scaled = self.scaler.transform(window.reshape(-1, F)).reshape(N, F)
        x = torch.tensor(scaled, dtype=torch.float32).unsqueeze(0)

        with torch.no_grad():
            logit = self.model(x).item()

        prob = torch.sigmoid(torch.tensor(logit)).item()

        self.smooth.append(prob)
        prob = float(np.mean(self.smooth))

        return (1 if prob > self.threshold else 0), prob

# ── CAMERA ───────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(CAM_INDEX)

if not cap.isOpened():
    raise RuntimeError("Camera failed to open")

print("🎥 Running live system... press 'q' to quit")

# ── MAIN LOOP ────────────────────────────────────────────────────────────
scaler = joblib.load(SCALER_PATH)

model = LSTMClassifier(input_size=50)  # adjust if needed
ckpt = torch.load(MODEL_PATH, map_location="cpu")

if isinstance(ckpt, dict):
    model.load_state_dict(ckpt["model_state_dict"])
else:
    model.load_state_dict(ckpt)

model.eval()

engine = InferenceEngine(model, scaler, 0.5)

# ── start OpenFace stream ────────────────────────────────
stream = OpenFaceStream(OPENFACE_BIN, cam_index=0)

print("🎥 Streaming OpenFace live...")

# ── main loop ─────────────────────────────────────────────
while True:

    window = stream.get_latest_window(WINDOW_SIZE)

    if window is not None:
        pred, prob = engine.predict(window)

        label = "DECEPTIVE" if pred else "TRUTHFUL"
        print(label, prob)

    # optional UI
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(frame, "Live OpenFace Stream", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

    if window is not None:
        cv2.putText(frame, f"{label} {prob:.3f}", (20, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 1,
                    (0,0,255) if pred else (0,255,0), 2)

    cv2.imshow("OpenFace Streaming Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

stream.stop()
cv2.destroyAllWindows()