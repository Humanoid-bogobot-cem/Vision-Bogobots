import csv
from datetime import datetime
import cv2
from ultralytics import YOLO

# Load a pretrained model (or replace with your custom "best.pt")
model = YOLO("/home/leog/Documents/bogobot/best_small.pt")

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

        # Run YOLO detection on the live frame
        results = model(frame, conf=0.25, verbose=False)
        result = results[0]

        timestamp = datetime.now().isoformat(timespec="milliseconds")

        if result.boxes is not None and len(result.boxes) > 0:
            boxes_xyxy = result.boxes.xyxy.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            cls_ids = result.boxes.cls.cpu().numpy().astype(int)

            for (x1, y1, x2, y2), conf, cls_id in zip(boxes_xyxy, confs, cls_ids):
                writer.writerow([
                    frame_idx,
                    timestamp,
                    cls_id,
                    model.names[cls_id],
                    round(float(conf), 4),
                    round(float(x1), 2),
                    round(float(y1), 2),
                    round(float(x2), 2),
                    round(float(y2), 2),
                ])
            # Flush to disk so detections aren't lost if closed abruptly
            f.flush()

        # Display live annotated feed
        annotated_frame = result.plot()
        cv2.imshow("YOLO Live Webcam Detection", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        frame_idx += 1
finally:
    cap.release()
    cv2.destroyAllWindows()
