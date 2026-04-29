# openface_realtime_fixed.py
import pandas as pd
import numpy as np
import time
from pathlib import Path
import torch
import joblib
from collections import deque
import cv2
import subprocess
import os
import signal

class OpenFaceRealtimeReader:
    """
    Reads OpenFace output CSV in real-time and extracts features
    """
    def __init__(self, output_dir="./openface_output"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Clear previous CSV
        self.csv_path = self.output_dir / "features.csv"
        if self.csv_path.exists():
            self.csv_path.unlink()
        
        self.last_frame = 0
        self.current_features = None
        self.frame_count = 0
        self.last_read_time = time.time()
        
    def update(self):
        """Read latest features from OpenFace CSV"""
        if not self.csv_path.exists():
            return None
        
        try:
            # Read CSV
            df = pd.read_csv(self.csv_path)
            
            if len(df) > self.last_frame:
                self.last_frame = len(df)
                latest = df.iloc[-1]
                
                # Extract features (22 features matching your model)
                features = []
                
                # 1. Head pose (3 features) - Rx, Ry, Rz
                features.extend([
                    latest.get('pose_Rx', 0),
                    latest.get('pose_Ry', 0), 
                    latest.get('pose_Rz', 0),
                ])
                
                # 2. Action Units (17 features)
                au_list = ['AU01', 'AU02', 'AU04', 'AU05', 'AU06', 'AU07', 
                          'AU09', 'AU10', 'AU12', 'AU14', 'AU15', 'AU17', 
                          'AU20', 'AU23', 'AU25', 'AU26', 'AU45']
                
                for au in au_list:
                    # Try both _r (regressed) and _c (continuous) versions
                    val = latest.get(f'{au}_r', latest.get(f'{au}_c', 0))
                    features.append(val)
                
                # 3. Gaze (2 features)
                features.extend([
                    latest.get('gaze_angle_x', 0),
                    latest.get('gaze_angle_y', 0)
                ])
                
                # Ensure we have exactly 22 features
                if len(features) > 22:
                    features = features[:22]
                elif len(features) < 22:
                    features.extend([0.0] * (22 - len(features)))
                
                self.current_features = np.array(features)
                self.frame_count += 1
                
                # Print occasional debug info
                if self.frame_count % 100 == 0:
                    print(f"📊 Processed {self.frame_count} frames, features shape: {len(features)}")
                
                return self.current_features
                
        except Exception as e:
            print(f"Error reading OpenFace output: {e}")
        
        return None

class OpenFaceRealTimeDetector:
    def __init__(self, model_path="models/lstm_model.pt", scaler_path="models/lstm_scaler.pkl"):
        print("Loading model...")
        
        # Load your trained model
        self.scaler = joblib.load(scaler_path)
        self.expected_features = getattr(self.scaler, 'n_features_in_', 22)
        
        print(f"Model expects {self.expected_features} features")
        
        from models_face.lstm import LSTMClassifier
        self.model = LSTMClassifier(input_size=self.expected_features)
        
        checkpoint = torch.load(model_path, map_location='cpu')
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.threshold = checkpoint.get('threshold', 0.5)
        else:
            self.model.load_state_dict(checkpoint)
            self.threshold = 0.5
        
        self.model.eval()
        
        # Window buffer
        self.window_size = 50
        self.feature_buffer = deque(maxlen=self.window_size)
        self.prediction_buffer = deque(maxlen=10)
        self.prob_buffer = deque(maxlen=10)
        
        # OpenFace reader
        self.openface_reader = OpenFaceRealtimeReader()
        
        print(f"✅ OpenFace Real-Time Detector Ready")
        print(f"   Features: {self.expected_features}")
        print(f"   Window size: {self.window_size}")
        print(f"   Threshold: {self.threshold}")
        
    def process_frame(self):
        """Get prediction from latest OpenFace frame"""
        features = self.openface_reader.update()
        
        if features is None:
            return None, 0.5
        
        self.feature_buffer.append(features)
        
        if len(self.feature_buffer) >= self.window_size:
            # Create window
            window = np.array(list(self.feature_buffer))
            
            # Scale features
            N, F = window.shape
            window_2d = window.reshape(-1, F)
            window_scaled = self.scaler.transform(window_2d)
            window_scaled = window_scaled.reshape(N, F)
            
            # Predict
            window_tensor = torch.tensor(window_scaled, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                logits = self.model(window_tensor)
                prob = torch.sigmoid(logits).numpy()[0]
            
            # Smooth predictions
            self.prob_buffer.append(prob)
            smoothed_prob = np.mean(self.prob_buffer)
            prediction = 1 if smoothed_prob > self.threshold else 0
            
            return prediction, smoothed_prob
        
        return None, 0.5

def run_openface_realtime():
    """
    Run OpenFace in background and read its output
    """
    print("="*60)
    print("🎥 OpenFace Real-Time Deception Detection")
    print("="*60)
    
    # Step 1: Start OpenFace in background
    openface_path = "/Users/shres/OpenFace/build/bin/FaceLandmarkVid"
    output_dir = "./openface_output"
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Clear old CSV
    csv_path = Path(output_dir) / "features.csv"
    if csv_path.exists():
        csv_path.unlink()
    
    # Check if OpenFace binary exists
    if not os.path.exists(openface_path):
        print(f"❌ OpenFace not found at: {openface_path}")
        print("Please update the path to your OpenFace installation")
        return
    
    # Start OpenFace process
    cmd = [
        openface_path,
        "-device", "0",
        "-out_dir", output_dir,
        "-out_csv_file", "features.csv",
        "-2Dfp", "-3Dfp", "-pose", "-aus", "-gaze",
        "-tracked"
    ]
    
    print("Starting OpenFace...")
    print(f"Command: {' '.join(cmd)}")
    
    try:
        openface_process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            preexec_fn=os.setsid if hasattr(os, 'setsid') else None
        )
    except Exception as e:
        print(f"❌ Failed to start OpenFace: {e}")
        return
    
    # Give OpenFace time to start
    print("Waiting for OpenFace to initialize...")
    time.sleep(5)
    
    # Check if OpenFace is running
    if openface_process.poll() is not None:
        print("❌ OpenFace process died immediately")
        stdout, stderr = openface_process.communicate()
        print(f"Stderr: {stderr.decode()}")
        return
    
    print("✅ OpenFace is running")
    
    # Step 2: Initialize detector
    detector = OpenFaceRealTimeDetector()
    
    # Step 3: Create display window
    cv2.namedWindow('Deception Detection', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Deception Detection', 800, 600)
    
    # Colors
    GREEN = (0, 255, 0)
    RED = (0, 0, 255)
    YELLOW = (0, 255, 255)
    WHITE = (255, 255, 255)
    BLUE = (255, 0, 0)
    
    print("\n🎥 Running... Press 'q' to quit")
    print("-"*60)
    
    # For displaying webcam feed (optional - may conflict with OpenFace)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("⚠️ Could not open webcam for display, using blank frame")
        use_webcam = False
    else:
        use_webcam = True
    
    frame_count = 0
    start_time = time.time()
    fps = 0
    last_fps_update = time.time()
    
    try:
        while True:
            # Read webcam frame for display (optional)
            if use_webcam:
                ret, frame = cap.read()
                if not ret:
                    frame = np.zeros((480, 640, 3), dtype=np.uint8)
            else:
                frame = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(frame, "Waiting for OpenFace...", (200, 240), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2)
            
            # Get prediction from OpenFace
            prediction, probability = detector.process_frame()
            
            # Update FPS
            frame_count += 1
            current_time = time.time()
            if current_time - last_fps_update >= 1.0:
                fps = frame_count / (current_time - start_time)
                last_fps_update = current_time
            
            # Create display
            display_frame = frame.copy()
            
            # Add overlay
            overlay = display_frame.copy()
            cv2.rectangle(overlay, (10, 10), (450, 200), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.7, display_frame, 0.3, 0, display_frame)
            
            # Title
            cv2.putText(display_frame, "OpenFace Deception Detection", 
                       (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2)
            
            # Status
            if prediction == 1:
                status = "⚠️  DECEPTIVE DETECTED"
                color = RED
            elif prediction == 0:
                status = "✅  TRUTHFUL"
                color = GREEN
            else:
                status = "🔄  Analyzing... (collecting frames)"
                color = YELLOW
            
            cv2.putText(display_frame, status, (20, 80), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            # Probability
            cv2.putText(display_frame, f"Deception Probability: {probability:.3f}", 
                       (20, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1)
            
            # Progress bar
            bar_width = int(probability * 410)
            cv2.rectangle(display_frame, (20, 135), (430, 155), (50, 50, 50), -1)
            bar_color = RED if probability > detector.threshold else GREEN
            cv2.rectangle(display_frame, (20, 135), (20 + bar_width, 155), bar_color, -1)
            
            # Threshold line
            threshold_x = 20 + int(detector.threshold * 410)
            cv2.line(display_frame, (threshold_x, 130), (threshold_x, 160), YELLOW, 2)
            
            # Info text
            cv2.putText(display_frame, f"FPS: {fps:.1f}", (20, 175), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1)
            
            frames_remaining = max(0, detector.window_size - len(detector.feature_buffer))
            cv2.putText(display_frame, f"Buffer: {len(detector.feature_buffer)}/{detector.window_size}", 
                       (20, 195), cv2.FONT_HERSHEY_SIMPLEX, 0.4, WHITE, 1)
            
            # Show OpenFace status
            if detector.openface_reader.frame_count > 0:
                cv2.putText(display_frame, f"OpenFace frames: {detector.openface_reader.frame_count}", 
                           (20, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.4, GREEN, 1)
            else:
                cv2.putText(display_frame, "Waiting for OpenFace data...", 
                           (20, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.4, YELLOW, 1)
            
            # Instructions
            cv2.putText(display_frame, "Press 'q' to quit", 
                       (20, display_frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, WHITE, 1)
            
            # Show frame
            cv2.imshow('Deception Detection', display_frame)
            
            # Check for quit
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                print("🔄 Resetting buffers...")
                detector.feature_buffer.clear()
                detector.prediction_buffer.clear()
                detector.prob_buffer.clear()
                
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Cleanup
        if use_webcam:
            cap.release()
        cv2.destroyAllWindows()
        
        # Stop OpenFace
        print("\nStopping OpenFace...")
        try:
            os.killpg(os.getpgid(openface_process.pid), signal.SIGTERM)
        except:
            try:
                openface_process.terminate()
            except:
                pass
        
        try:
            openface_process.wait(timeout=5)
        except:
            openface_process.kill()
            
        print("✅ OpenFace stopped")
        print("="*60)

def test_simple():
    """Simple test to verify OpenFace output is being generated"""
    print("Testing OpenFace output...")
    output_dir = Path("./openface_output")
    csv_path = output_dir / "features.csv"
    
    for i in range(30):
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            print(f"Found {len(df)} frames in OpenFace output")
            if len(df) > 0:
                print(f"Latest frame features: {df.iloc[-1].to_dict().keys()}")
                return True
        time.sleep(1)
        print(f"Waiting... {i+1}/30")
    
    print("No OpenFace output detected")
    return False

if __name__ == "__main__":
    # First test if OpenFace is producing output
    print("Step 1: Testing OpenFace...")
    print("Make sure OpenFace is running in another terminal with:")
    print("cd ~/OpenFace/build && ./bin/FaceLandmarkVid -device 0 -out_dir ./openface_output -out_csv_file features.csv -2Dfp -3Dfp -pose -aus -gaze")
    print()
    
    # Wait for user to start OpenFace
    input("Press Enter after OpenFace is running...")
    
    # Test connection
    if test_simple():
        print("\n✅ OpenFace is working! Starting detection...\n")
        run_openface_realtime()
    else:
        print("\n❌ OpenFace not detected. Please run OpenFace in another terminal first.")