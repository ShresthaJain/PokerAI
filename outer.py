import threading
import time
import realtime_rolling as realtime_rolling

# Poll in the BACKGROUND thread
def poll_prob():
    while True:
        prediction, probability = realtime_rolling.get_prob()
        print(f"Latest prob: {probability:.3f} | prediction: {prediction}")
        time.sleep(1)

t = threading.Thread(target=poll_prob, daemon=True)
t.start()

# run() stays on the MAIN thread (required for OpenCV GUI on macOS)
realtime_rolling.run()