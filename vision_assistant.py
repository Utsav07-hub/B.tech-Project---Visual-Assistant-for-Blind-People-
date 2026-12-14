
import sys
import time
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch

# Project paths
BASE_DIR = Path(__file__).resolve().parent
YOLO_DIR = BASE_DIR / "ONNX-YOLOv6-Realsense"

sys.path.insert(0, str(YOLO_DIR))
from YOLOv6.YOLOv6 import YOLOv6

# COCO object labels
CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane",
    "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat",
    "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
    "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet",
    "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator",
    "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush"
]

# Load YOLOv6
model_path = YOLO_DIR / "models" / "yolov6n.onnx"
detector = YOLOv6(str(model_path), conf_thres=0.5)

# Load MiDaS
print("Loading depth model...")
device = torch.device("cpu")

midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
midas.to(device).eval()

transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
transform = transforms.small_transform

print("Vision assistant ready!")

def get_depth_map(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    batch = transform(rgb).to(device)

    with torch.no_grad():
        prediction = midas(batch)
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=frame.shape[:2],
            mode="bicubic",
            align_corners=False
        ).squeeze()

    return prediction.cpu().numpy()


def describe_objects(boxes, class_ids, depth_map, frame_width):
    descriptions = []

    for box, class_id in zip(boxes, class_ids):
        x1, y1, x2, y2 = map(int, box)

        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(depth_map.shape[1], x2)
        y2 = min(depth_map.shape[0], y2)

        if x2 <= x1 or y2 <= y1:
            continue

        # Sample the middle of the detected object
        crop = depth_map[
            y1 + (y2-y1)//4 : y2 - (y2-y1)//4,
            x1 + (x2-x1)//4 : x2 - (x2-x1)//4
        ]

        if crop.size == 0:
            continue

        depth_score = float(np.median(crop))

        # MiDaS gives relative inverse depth:
        # higher values generally indicate nearer objects.
        low, high = np.percentile(depth_map, [10, 90])
        relative = (depth_score - low) / (high - low + 1e-6)

        if relative > 0.67:
            distance = "relatively close"
        elif relative > 0.33:
            distance = "at a medium relative distance"
        else:
            distance = "farther away"

        center_x = (x1 + x2) / 2

        if center_x < frame_width / 3:
            position = "on your left"
        elif center_x > 2 * frame_width / 3:
            position = "on your right"
        else:
            position = "ahead"

        label = CLASSES[int(class_id)]
        descriptions.append(f"{label} {position}, {distance}")

    return descriptions


def speak(message):
    return subprocess.Popen(["say", message])


# Open camera
camera = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

if not camera.isOpened():
    raise RuntimeError("Could not open camera.")

last_message = ""
last_speech_time = 0
speech_process = None

print("Press S to speak now. Press Q to quit.")

while True:
    success, frame = camera.read()

    if not success:
        break

    # YOLO object detection
    boxes, scores, class_ids = detector(frame)

    # MiDaS depth estimation
    depth_map = get_depth_map(frame)

    descriptions = describe_objects(
        boxes, class_ids, depth_map, frame.shape[1]
    )

    # Draw YOLO detections
    output = detector.draw_detections(frame.copy())

    # Show depth map
    depth_display = cv2.normalize(
        depth_map, None, 0, 255, cv2.NORM_MINMAX
    ).astype(np.uint8)

    cv2.imshow("Camera - Object Detection", output)
    cv2.imshow("Relative Depth", depth_display)

    # Prepare announcement (limit to 3 objects)
    message = ", ".join(descriptions[:3])

    now = time.time()
    ready_to_speak = (
        speech_process is None or speech_process.poll() is not None
    )

    # Announce only when scene changes, with a cooldown
    if (
        message
        and message != last_message
        and now - last_speech_time >= 5
        and ready_to_speak
    ):
        speech_process = speak(message)
        last_message = message
        last_speech_time = now

    key = cv2.waitKey(1) & 0xFF

    if key == ord("s") and message and ready_to_speak:
        speech_process = speak(message)
        last_message = message
        last_speech_time = now

    if key == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()

if speech_process and speech_process.poll() is None:
    speech_process.terminate()

