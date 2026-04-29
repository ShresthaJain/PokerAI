# openface_realtime_integration.py
import subprocess
import time
import pandas as pd
import numpy as np
from pathlib import Path
import os

class OpenFaceRealtimeProcessor:
    """
    Manages OpenFace process and extracts features in real-time
    """
    def __init__(self, openface_build_path="/path/to/OpenFace/build"):
        self.openface_path = openface_build_path
        self.output_dir = Path("./realtime_openface_output")
        self.output_dir.mkdir(exist_ok=True)
        
        self.process = None
        self.feature_history = []
        
    def start(self):
        """Start OpenFace in real-time mode"""
        # Command to run OpenFace on webcam
        cmd = [
            f"{self.openface_path}/bin/FaceLandmarkVid",
            "-device", "0",  # Webcam device
            "-out_dir", str(self.output_dir),
            "-2Dfp",  # Output 2D facial landmarks
            "-3Dfp",  # Output 3D facial landmarks
            "-pdmparams",  # Output PDM parameters
            "-pose",  # Output head pose
            "-aus",  # Output Action Units
            "-gaze",  # Output gaze direction
            "-tracked",  # Track across frames
            "-simulate", "1"  # Simulate camera
        ]
        
        self.process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        print("✅ OpenFace started in real-time mode")
        time.sleep(2)  # Allow OpenFace to initialize
        
    def get_latest_features(self):
        """Get the most recent features from OpenFace output"""
        csv_path = self.output_dir / "processed_faces.csv"
        
        if csv_path.exists():
            try:
                df = pd.read_csv(csv_path)
                if len(df) > 0:
                    latest = df.iloc[-1]
                    
                    # Extract relevant features
                    features = []
                    
                    # Head pose (3 features)
                    features.extend([latest.get('pose_Rx', 0), 
                                   latest.get('pose_Ry', 0), 
                                   latest.get('pose_Rz', 0)])
                    
                    # Action Units (17 AUs)
                    for i in range(1, 18):
                        features.append(latest.get(f'AU{i}_c', 0))
                    
                    # Eye gaze (2 features)
                    features.extend([latest.get('gaze_angle_x', 0),
                                   latest.get('gaze_angle_y', 0)])
                    
                    # Facial landmarks (x,y for 68 points = 136 features)
                    for i in range(68):
                        features.append(latest.get(f'x_{i}', 0))
                        features.append(latest.get(f'y_{i}', 0))
                    
                    return np.array(features)
            except Exception as e:
                print(f"Error reading OpenFace output: {e}")
        
        return None
    
    def stop(self):
        """Stop OpenFace process"""
        if self.process:
            self.process.terminate()
            self.process.wait()
            print("OpenFace stopped")