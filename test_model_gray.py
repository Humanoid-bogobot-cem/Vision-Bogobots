import csv
from datetime import datetime
import cv2
from ultralytics import YOLO

# Load your custom grayscale model
model = YOLO("/home/leog/Documents/bogobot/best_gray.pt")

camera_index = 0  # 0 = built-in/default webcam, 1 = external USB webcam

cap = cv2.VideoCapture(camera_index)
if not cap.isOpened():
    raise RuntimeError(f"Could not open webcam at index {camera_index}")

# Optional: set capture resolution (lower = faster FPS)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

frame_idx = 0

try:
    print("Webcam running. Press 'q' in the video window to stop.")

    while True:
        success, frame = cap.read()
        if not success:
            print("Failed to grab frame from webcam.")
            break

        # Convert BGR webcam frame to 1-channel grayscale
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Run YOLO detection on the grayscale frame
        results = model(gray_frame, conf=0.25, verbose=False)
        result = results[0]

        timestamp = datetime.now().isoformat(timespec="milliseconds")

        # Display live annotated feed (grayscale background with colored boxes)
        annotated_frame = result.plot()
        cv2.imshow("YOLO Live Webcam Detection", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        frame_idx += 1
finally:
    cap.release()
    cv2.destroyAllWindows()
