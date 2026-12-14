import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime

# Support both `python -m YOLOv6.YOLOv6` and running this file directly from
# the project root or an IDE's Run button.
if __package__:
    from .utils import xywh2xyxy, nms, draw_detections
else:
    from utils import xywh2xyxy, nms, draw_detections


class YOLOv6:

    def __init__(self, path, conf_thres=0.7, iou_thres=0.5):
        self.conf_threshold = conf_thres
        self.iou_threshold = iou_thres

        # Initialize model
        self.initialize_model(path)

    def __call__(self, image):
        return self.detect_objects(image)

    def initialize_model(self, path):
        self.session = onnxruntime.InferenceSession(path,
                                                    providers=['CPUExecutionProvider']) # 'CUDAExecutionProvider'])
        # Get model info 
        self.get_input_details()
        self.get_output_details()

    def detect_objects(self, image):
        input_tensor = self.prepare_input(image)

        # Perform inference on the image
        output = self.inference(input_tensor)

        # Process output data
        self.boxes, self.scores, self.class_ids = self.process_output(output)

        return self.boxes, self.scores, self.class_ids

    def prepare_input(self, image):
        self.img_height, self.img_width = image.shape[:2]

        input_img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Resize input image
        input_img = cv2.resize(input_img, (self.input_width, self.input_height))

        # Scale input pixel values to 0 to 1
        input_img = input_img / 255.0
        input_img = input_img.transpose(2, 0, 1)
        input_tensor = input_img[np.newaxis, :, :, :].astype(np.float32)

        return input_tensor


    def inference(self, input_tensor):
        start = time.perf_counter()
        outputs = self.session.run(self.output_names, {self.input_names[0]: input_tensor})[0]

        # print(f"Inference time: {(time.perf_counter() - start)*1000:.2f} ms")
        return outputs

    def process_output(self, output):
        predictions = np.squeeze(output)

        # Ensure a single prediction is still represented as a 2D array.
        if predictions.ndim == 1:
            predictions = predictions[np.newaxis, :]
        if predictions.size == 0 or predictions.shape[1] <= 5:
            return np.empty((0, 4)), np.empty((0,)), np.empty((0,), dtype=int)

        # Filter out object confidence scores below threshold
        obj_conf = predictions[:, 4]
        object_mask = obj_conf > self.conf_threshold
        predictions = predictions[object_mask]
        obj_conf = obj_conf[object_mask]
        if predictions.shape[0] == 0:
            return np.empty((0, 4)), np.empty((0,)), np.empty((0,), dtype=int)

        # Multiply class confidence with bounding box confidence
        predictions[:, 5:] *= obj_conf[:, np.newaxis]

        # Get the scores
        scores = np.max(predictions[:, 5:], axis=1)

        # Filter out the objects with a low score
        score_mask = scores > self.conf_threshold
        predictions = predictions[score_mask]
        scores = scores[score_mask]
        if predictions.shape[0] == 0:
            return np.empty((0, 4)), np.empty((0,)), np.empty((0,), dtype=int)

        # Get the class with the highest confidence
        class_ids = np.argmax(predictions[:, 5:], axis=1)

        # Get bounding boxes for each object
        boxes = self.extract_boxes(predictions)

        # Apply non-maxima suppression to suppress weak, overlapping bounding boxes
        indices = nms(boxes, scores, self.iou_threshold)

        return boxes[indices], scores[indices], class_ids[indices]

    def extract_boxes(self, predictions):
        # Extract boxes from predictions
        boxes = predictions[:, :4]

        # Scale boxes to original image dimensions
        boxes /= np.array([self.input_width, self.input_height, self.input_width, self.input_height])
        boxes *= np.array([self.img_width, self.img_height, self.img_width, self.img_height])

        # Convert boxes to xyxy format
        boxes = xywh2xyxy(boxes)

        return boxes

    def draw_detections(self, image, draw_scores=True, mask_alpha=0.4):
        return draw_detections(image, self.boxes, self.scores, self.class_ids, mask_alpha)

    def get_input_details(self):
        model_inputs = self.session.get_inputs()
        self.input_names = [model_inputs[i].name for i in range(len(model_inputs))]

        self.input_shape = model_inputs[0].shape
        self.input_height = self.input_shape[2]
        self.input_width = self.input_shape[3]

    def get_output_details(self):
        model_outputs = self.session.get_outputs()
        self.output_names = [model_outputs[i].name for i in range(len(model_outputs))]



if __name__ == '__main__':
    # Resolve model path relative to this Python file
    project_dir = Path(__file__).resolve().parent.parent
    model_path = project_dir / "models" / "yolov6n.onnx"

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    print(f"Loading model: {model_path}")

    # Initialize YOLOv6
    yolov6_detector = YOLOv6(
        str(model_path),
        conf_thres=0.3,
        iou_thres=0.5
    )

    # Load test image
    image_path = Path(__file__).resolve().parent.parent / "test.jpg"

    img = cv2.imread(str(image_path))

    if img is None:
        raise RuntimeError(f"Could not load image: {image_path}")

    print("Image loaded:", img.shape)

    # Detect objects
    yolov6_detector(img)

    # Draw detections
    combined_img = yolov6_detector.draw_detections(img)

    cv2.namedWindow("Output", cv2.WINDOW_NORMAL)
    cv2.imshow("Output", combined_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
