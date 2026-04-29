import os
import subprocess

OPENFACE_BIN = "/Users/shres/Desktop/Junior year/Semester 2/CS 4641/Project_code/OpenFace/build/bin/FeatureExtraction"
OPENFACE_DIR = "/Users/shres/Desktop/Junior year/Semester 2/CS 4641/Project_code/OpenFace/build/bin"

INPUT_BASE = "/Users/shres/Desktop/Junior year/Semester 2/CS 4641/Project_code/datasets/Real-life_Deception_Detection_2016/Clips"
OUTPUT_BASE = "/Users/shres/Desktop/Junior year/Semester 2/CS 4641/Project_code/datasets/Real-life_Deception_Detection_2016/outputs"

for label in ["Deceptive", "Truthful"]:
    input_folder = os.path.join(INPUT_BASE, label)
    output_folder = os.path.join(OUTPUT_BASE, label)

    os.makedirs(output_folder, exist_ok=True)

    for file in sorted(os.listdir(input_folder)):
        if file.endswith(".mp4"):
            input_path = os.path.join(input_folder, file)

            cmd = [
                OPENFACE_BIN,
                "-f", input_path,
                "-out_dir", output_folder,
                "-aus",
                "-pose",
                "-gaze",
                "-2Dfp",
                "-3Dfp"
            ]

            print(f"Processing {file}...")
            result = subprocess.run(cmd, cwd=OPENFACE_DIR, capture_output=True, text=True)
            
            if result.returncode != 0:
                print(f"  ERROR on {file}:")
                print(result.stderr)
            else:
                print(f"  Done: {file}")