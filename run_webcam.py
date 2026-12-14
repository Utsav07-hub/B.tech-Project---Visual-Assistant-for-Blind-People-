import sys
import cv2
from pathlib import Path

# Locate YOLOv6 project directory
BASE_DIR = Path(__file__).resolve().parent
YOLO_DIR = BASE_DIR / "ONNX-YOLOv6-Realsense"

# Add YOLOv6 directory to Python import path
sys.path.insert(0, str(YOLO_DIR))

from YOLOv6.YOLOv6 import YOLOv6

# Load model
model_path = YOLO_DIR / "models" / "yolov6n.onnx"

model = YOLOv6(
    str(model_path),
    conf_thres=0.45,
    iou_thres=0.5
)

# Open Mac webcam
cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

if not cap.isOpened():
    raise RuntimeError("Cannot access Mac webcam")

print("Visual Assistant started. Press Q to quit.")

try:
    while True:
        ret, frame = cap.read()

        if not ret:
            print("Failed to capture frame")
            break

        model(frame)

        output = model.draw_detections(frame)

        cv2.imshow("Visual Assistant - Live Detection", output)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
