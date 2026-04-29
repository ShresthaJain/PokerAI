"""
realtime_rolling.py  — fixed pause / resume

Key fixes vs original:
  1. resume() now clears BOTH paused AND _pause_after_chunk flags.
  2. pause() no longer calls cv2.destroyAllWindows() — that killed the
     deception-detection window permanently.  The display loop itself
     handles skipping frames while paused.
  3. The display loop re-opens its preview camera only when not paused,
     so there is no fight with the card-capture window.
"""

import pandas as pd
import numpy as np
import time
import subprocess
import threading
import torch
import joblib
from pathlib import Path
from collections import deque
import cv2
import os
import signal
from models_face.lstm import LSTMClassifier
import atexit
import signal
#from WithDeceit_face import capture_cards   # only used from main thread
import WithDeceit_face
import re

# ── CONFIG ──────────────────────────────────────────────────────────────────
OPENFACE_BIN   = "/Users/shres/Desktop/Junior year/Semester 2/CS 4641/Project_code/OpenFace/build/bin/FeatureExtraction"
MODEL_PATH     = "/Users/shres/Desktop/Junior year/Semester 2/CS 4641/Project_code/models_face/lstm_model.pt"
SCALER_PATH    = "/Users/shres/Desktop/Junior year/Semester 2/CS 4641/Project_code/models_face/lstm_scaler.pkl"
WORK_DIR       = Path("/Users/shres/openface_output")
CHUNK_SECS     = 3
OVERLAP_FRAMES = 25
WINDOW_SIZE    = 50
THRESHOLD      = 0.50
# ────────────────────────────────────────────────────────────────────────────

AU_LIST = [1,2,4,5,6,7,9,10,12,14,15,17,20,23,25,26,45]

FEATURE_ORDER = (
    ["pose_Rx", "pose_Ry", "pose_Rz"] +
    [f"AU{n:02d}_r" for n in AU_LIST] +
    ["gaze_angle_x", "gaze_angle_y"]
)

INPUT_SIZE = len(FEATURE_ORDER)

def _get_builtin_camera_index() -> int:
    """Use ffmpeg to list AVFoundation devices and return the index of the built-in FaceTime camera."""
    result = subprocess.run(
        ["ffmpeg", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
        capture_output=True, text=True
    )
    output = result.stderr  # ffmpeg prints device list to stderr
    for line in output.splitlines():
        # Built-in camera is usually named "FaceTime HD Camera" or similar
        if "macbook" in line.lower():
            # Line looks like: [AVFoundation indev @ ...] [0] FaceTime HD Camera
            import re
            match = re.search(r'\[(\d+)\]', line)
            if match:
                idx = int(match.group(1))
                # print(f"✅ Found built-in camera at index {idx}: {line.strip()}")
                return idx
    print("⚠️  Could not identify built-in camera by name, defaulting to index 0")
    return 0

#FACE_CAM_INDEX = _get_builtin_camera_index()
FACE_CAM_INDEX = 1

def _emergency_cleanup(signum=None, frame=None):
    global _DETECTOR
    if _DETECTOR:
        _DETECTOR.stop()
    subprocess.run(["pkill", "-f", "FeatureExtraction"], capture_output=True)
    subprocess.run(["pkill", "-f", "ffmpeg.*avfoundation"], capture_output=True)
    if signum is not None:
        raise SystemExit(0)

atexit.register(_emergency_cleanup)
signal.signal(signal.SIGTERM, _emergency_cleanup)
signal.signal(signal.SIGINT,  _emergency_cleanup)


def extract_features(df_row):
    feats = []
    for col in ["pose_Rx", "pose_Ry", "pose_Rz"]:
        feats.append(float(df_row[col]))
    for au in AU_LIST:
        col = f"AU{au:02d}_r"
        feats.append(float(df_row[col]))
    feats.append(float(df_row["gaze_angle_x"]))
    feats.append(float(df_row["gaze_angle_y"]))
    return np.array(feats, dtype=np.float32)


class RollingDetector:
    def __init__(self):
        self._current_ffmpeg: subprocess.Popen | None = None
        self.scaler = joblib.load(SCALER_PATH)

        # ── pause flags ────────────────────────────────────────────────────
        # paused           : display loop skips rendering (non-blocking check)
        # _pause_after_chunk : worker drains current chunk then waits
        self.paused            = False
        self._pause_after_chunk = False

        self.model = LSTMClassifier(input_size=INPUT_SIZE)
        ckpt = torch.load(MODEL_PATH, map_location='cpu')
        if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
            self.model.load_state_dict(ckpt['model_state_dict'])
            self.threshold = ckpt.get('threshold', THRESHOLD)
        else:
            self.model.load_state_dict(ckpt)
            self.threshold = THRESHOLD
        self.model.eval()
        print(f"✅ Model loaded  |  threshold={self.threshold}")

        self.feature_buffer = deque(maxlen=WINDOW_SIZE * 4)
        self.prob_buffer    = deque(maxlen=2)

        self.latest_prob       = 0.5
        self.latest_prediction = None
        self.chunk_index       = 0
        self.lock              = threading.Lock()

    # ── recording ──────────────────────────────────────────────────────────
    # def _record_chunk(self, path: Path):
    #     cmd = [
    #         "ffmpeg", "-y",
    #         "-f", "avfoundation",
    #         "-framerate", "30",
    #         "-i", "1:none",
    #         "-t", str(CHUNK_SECS),
    #         str(path)
    #     ]
    #     proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    #     self._current_ffmpeg = proc
    #     proc.wait()
    #     self._current_ffmpeg = None

    def stop(self):
        self._running = False
        if hasattr(self, '_ffmpeg_proc') and self._ffmpeg_proc.poll() is None:
            self._ffmpeg_proc.terminate()
            try:
                self._ffmpeg_proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._ffmpeg_proc.kill()
        if self._current_ffmpeg and self._current_ffmpeg.poll() is None:
            self._current_ffmpeg.terminate()
            try:
                self._current_ffmpeg.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self._current_ffmpeg.kill()
        self._current_ffmpeg = None

    # ── openface ───────────────────────────────────────────────────────────
    def _run_openface(self, video_path: Path, csv_name: str) -> Path:
        cmd = [
            OPENFACE_BIN,
            "-f", str(video_path),
            "-out_dir", str(WORK_DIR),
            "-out_csv_file", csv_name,
            "-pose", "-aus", "-gaze",
            "-2Dfp", "-3Dfp",
        ]

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=20)

            if result.returncode != 0:
                print(f"❌ OpenFace failed on {video_path.name}")
                print("STDERR:\n", result.stderr[:1000])
                print("STDOUT:\n", result.stdout[:500])
            # else:
            #     print(f"✅ OpenFace ran on {video_path.name}")

        except subprocess.TimeoutExpired:
            print(f"⚠️ OpenFace timed out on {video_path.name}")

        return WORK_DIR / f"{video_path.stem}.csv"

    # ── inference ──────────────────────────────────────────────────────────
    def _infer(self):
        if len(self.feature_buffer) < WINDOW_SIZE:
            return None, 0.5

        window = np.array(list(self.feature_buffer)[-WINDOW_SIZE:])
        N, F   = window.shape
        scaled = self.scaler.transform(window.reshape(-1, F)).reshape(N, F)
        tensor = torch.tensor(scaled, dtype=torch.float32).unsqueeze(0)

        with torch.no_grad():
            logits = self.model(tensor).item()

        prob = torch.sigmoid(torch.tensor(logits)).item()
        self.prob_buffer.append(prob)
        smoothed = float(np.mean(self.prob_buffer))
        pred = 1 if smoothed > self.threshold else 0
        return pred, smoothed

    # ── background worker ──────────────────────────────────────────────────
    def _worker(self):
        while self._running:
            while self._pause_after_chunk:
                time.sleep(0.1)
                if not self._running:
                    return

            idx        = self.chunk_index
            video_path = WORK_DIR / f"chunk_{idx}.avi"
            csv_name   = f"chunk_{idx}.csv"

            # print(f"⏳ Worker waiting for chunk {idx}...")   # ← ADD

            if not self._wait_for_chunk(video_path):
                print(f"⚠️  Chunk {idx}: timed out waiting")
                self.chunk_index += 1
                continue

            # print(f"🎬 Processing chunk {idx}...")           # ← ADD
            time.sleep(0.5)
            csv_path = self._run_openface(video_path, csv_name)
            # print(f"   CSV exists: {csv_path.exists()}")     # ← ADD

            if csv_path.exists():
                try:
                    df = pd.read_csv(csv_path)
                    df.columns = df.columns.str.strip()
                    # print(f"   Rows: {len(df)}  |  Has required cols: {all(col in df.columns for col in FEATURE_ORDER)}")  # ← ADD

                    if len(df) < 5 or not all(col in df.columns for col in FEATURE_ORDER):
                        print(f"   ⚠️  Skipping — bad CSV. Columns found: {list(df.columns[:10])}")  # ← ADD
                        self.chunk_index += 1   # ← ADD (was missing! causes infinite loop on bad chunk)
                        continue

                    df = df[FEATURE_ORDER].dropna()
                    # print(f"   After dropna: {len(df)} rows")  # ← ADD
                    if len(df) < 40:
                        # print("⚠️ Skipping short chunk")
                        self.chunk_index += 1
                        continue
                    else:
                        for _, row in df.iterrows():
                            self.feature_buffer.append(extract_features(row))
                        pred, prob = self._infer()
                        # print(f"   ✅ Chunk {idx}: pred={pred}  prob={prob:.3f}  buffer={len(self.feature_buffer)}")  # ← ADD
                        with self.lock:
                            self.latest_prediction = pred
                            self.latest_prob        = prob
                except Exception as e:
                    print(f"Chunk {idx} parse error: {e}")
            else:
                print(f"⚠️  Chunk {idx}: no CSV generated")

            try:
                video_path.unlink()
                csv_path.unlink()
            except Exception:
                pass

            self.chunk_index += 1

    # ── recording segmenter ────────────────────────────────────────────────
    def _start_continuous_recording(self):
        self._ffmpeg_proc = subprocess.Popen([
            "ffmpeg", "-y",

            # ✅ FIX 1: force input framerate properly
            "-f", "avfoundation",
            "-framerate", "30",              # keep
            "-video_size", "640x480",        # ✅ force resolution EARLY
            "-pixel_format", "uyvy422",
            "-i", "MacBook Air Camera:none",

            # ✅ FIX 2: normalize timestamps (CRITICAL)
            "-vf", "fps=30",                 # force output fps

            # ✅ FIX 3: sane encoding
            "-preset", "ultrafast",
            "-crf", "28",

            # ✅ FIX 4: segmentation stability
            "-f", "segment",
            "-segment_time", str(CHUNK_SECS),
            "-segment_format", "avi",
            "-reset_timestamps", "1",

            "-c:v", "mpeg4",        # instead of libx264
            "-vtag", "xvid",        # important for OpenCV compatibility
            "-pix_fmt", "yuv420p",
            "-q:v", "5",


            "-segment_atclocktime", "1",     # 🔥 IMPORTANT

            str(WORK_DIR / "chunk_%d.avi")

        ], stderr=subprocess.DEVNULL)

        # def _log_stderr():
        #     for line in self._ffmpeg_proc.stderr:
        #         print("[ffmpeg]", line.decode().strip())

        # threading.Thread(target=_log_stderr, daemon=True).start()

    def _wait_for_chunk(self, video_path: Path, timeout=15) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if video_path.exists() and video_path.stat().st_size > 100_000:  # at least 100KB
                time.sleep(1.0)  # give ffmpeg time to finalize index
                return True
            time.sleep(0.2)
        return False

    def start(self):
        self._running = True
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        self._start_continuous_recording()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def get_result(self):
        with self.lock:
            return self.latest_prediction, self.latest_prob


# ── module-level singleton ───────────────────────────────────────────────────
_DETECTOR: RollingDetector | None = None


def start_detector():
    global _DETECTOR
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    _DETECTOR = RollingDetector()
    _DETECTOR.start()


# ── pause / resume (FIXED) ───────────────────────────────────────────────────
def pause():
    """
    Signal the detector to pause after the current chunk finishes.
    Does NOT destroy any windows — the display loop checks self.paused
    and skips rendering on its own.
    """
    global _DETECTOR
    if _DETECTOR:
        _DETECTOR._pause_after_chunk = True   # worker will stop after current chunk
        _DETECTOR.paused             = True   # display loop skips frames


def resume():
    """
    Clear ALL pause flags so both the worker and the display loop continue.
    Original bug: only cleared `paused`, leaving `_pause_after_chunk=True`
    which kept the worker permanently blocked.
    """
    global _DETECTOR
    if _DETECTOR:
        _DETECTOR._pause_after_chunk = False  # ← was missing in original
        _DETECTOR.paused             = False


# ── display loop ─────────────────────────────────────────────────────────────
def run_display(frame_source, cam_card, capture_req_q, capture_res_q, stop_event):
    global _DETECTOR

    GREEN  = (0, 255, 0)
    RED    = (0, 0, 255)
    YELLOW = (0, 255, 255)
    WHITE  = (255, 255, 255)

    # Face-display camera (index 1) — separate from card camera (index 0)
  #  cap = None
    
    time.sleep(1)

    cap = cv2.VideoCapture(FACE_CAM_INDEX, cv2.CAP_AVFOUNDATION)

    # 🔥 HARD LOCK camera properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    # Optional but helps consistency
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    # print("Camera settings:",
    #   cap.get(cv2.CAP_PROP_FRAME_WIDTH),
    #   cap.get(cv2.CAP_PROP_FRAME_HEIGHT),
    #   cap.get(cv2.CAP_PROP_FPS))
    
    if cap.isOpened():
        ret, test_frame = cap.read()
        if ret and test_frame is not None:
            frame_source = lambda: cap.read()[1]
            # print(f"✅ Face display camera opened at index {FACE_CAM_INDEX}")
        else:
            cap.release()
            cap = None
            frame_source = lambda: np.zeros((480, 640, 3), dtype=np.uint8)
    else:
        cap = None
        frame_source = lambda: np.zeros((480, 640, 3), dtype=np.uint8)

    # if frame_source is None:
    #     cap = cv2.VideoCapture(1, cv2.CAP_AVFOUNDATION)
    #     if cap.isOpened():
    #         frame_source = lambda: cap.read()[1]
    #     else:
    #         cap = None
    #         frame_source = lambda: np.zeros((480, 640, 3), dtype=np.uint8)

    print("\n🎥 Running … press 'q' to quit\n")
    try:
        while not stop_event.is_set():
            if not capture_req_q.empty():
                num_expected, window_name = capture_req_q.get()

                print("[Main] Pausing face stream for card capture...")

                # Perform capture HERE (main thread owns camera)
                cards = WithDeceit_face.capture_cards(cam_card, num_expected, window_name)

                capture_res_q.put(cards)

                print("[Main] Capture done, resuming face stream...")
                continue
            # ── service card-capture requests from game thread ─────────────
            # if capture_req_q and not capture_req_q.empty():
            #     num_expected, window_name = capture_req_q.get()
            #     result = WithDeceit_face.capture_cards(cam_card, num_expected, window_name, 10)
            #     capture_res_q.put(result)
            #     continue

            # ── while paused: keep event loop alive but skip rendering ─────
            if _DETECTOR and _DETECTOR.paused:
                if cv2.waitKey(30) & 0xFF == ord('q'):
                    break
                time.sleep(0.1)
                continue

            frame = frame_source()
            if frame is None:
                frame = np.zeros((480, 640, 3), dtype=np.uint8)

            prediction, probability = (
                _DETECTOR.get_result() if _DETECTOR else (None, 0.5)
            )

            disp    = frame.copy()
            overlay = disp.copy()
            cv2.rectangle(overlay, (10, 10), (460, 210), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.65, disp, 0.35, 0, disp)

            cv2.putText(disp, "Deception Detection (rolling chunks)",
                        (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 2)

            if prediction is None:
                label, color = "Warming up … collecting frames", YELLOW
            elif prediction == 1:
                label, color = "DECEPTIVE DETECTED", RED
            else:
                label, color = "TRUTHFUL", GREEN

            cv2.putText(disp, label, (20, 78),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
            cv2.putText(disp, f"Deception prob: {probability:.3f}",
                        (20, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1)

            bar = int(probability * 420)
            cv2.rectangle(disp, (20, 130), (440, 150), (50, 50, 50), -1)
            cv2.rectangle(disp, (20, 130), (20 + bar, 150),
                          RED if probability > _DETECTOR.threshold else GREEN, -1)
            tx = 20 + int(_DETECTOR.threshold * 420)
            cv2.line(disp, (tx, 125), (tx, 155), YELLOW, 2)

            cv2.putText(disp, f"Chunk: {_DETECTOR.chunk_index}  |  "
                              f"Buffer: {len(_DETECTOR.feature_buffer)} frames",
                        (20, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.42, WHITE, 1)
            cv2.putText(disp, f"Chunk duration: {CHUNK_SECS}s  |  "
                              f"Window: {WINDOW_SIZE} frames",
                        (20, 195), cv2.FONT_HERSHEY_SIMPLEX, 0.42, WHITE, 1)
            cv2.putText(disp, "Press 'q' to quit",
                        (20, disp.shape[0] - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, WHITE, 1)

            cv2.imshow("Deception Detection", disp)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        if _DETECTOR:
            _DETECTOR.stop()
        if cap:
            cap.release()
        cv2.destroyAllWindows()

    return probability


def run():
    start_detector()
    run_display()


def get_prob():
    global _DETECTOR
    if _DETECTOR is None:
        return None, 0.5
    return _DETECTOR.get_result()


if __name__ == "__main__":
    if not Path(OPENFACE_BIN).exists():
        print(f"❌ FeatureExtraction not found at:\n   {OPENFACE_BIN}")
    elif not Path(MODEL_PATH).exists():
        print(f"❌ Model not found at: {MODEL_PATH}")
    else:
        run()