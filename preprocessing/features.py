import subprocess
import numpy as np
import pandas as pd
import os
import tempfile
import cv2

OPENFACE_EXE = "/path/to/OpenFace/build/bin/FeatureExtraction"

def extract_features(frame):
    """
    Runs OpenFace on a single frame and returns feature vector.
    """

    with tempfile.TemporaryDirectory() as tmpdir:
        img_path = os.path.join(tmpdir, "frame.jpg")
        out_dir = tmpdir

        cv2.imwrite(img_path, frame)

        cmd = [
            OPENFACE_EXE,
            "-f", img_path,
            "-out_dir", out_dir,
            "-aus", "-pose", "-gaze"
        ]

        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        # OpenFace outputs CSV
        csv_path = os.path.join(out_dir, "frame.csv")

        df = pd.read_csv(csv_path)

        # remove metadata columns (adjust based on your training preprocessing)
        feature_vector = df.drop(columns=[
            "frame", "face_id", "timestamp", "confidence"
        ], errors="ignore").values[0]

        return np.array(feature_vector, dtype=np.float32)