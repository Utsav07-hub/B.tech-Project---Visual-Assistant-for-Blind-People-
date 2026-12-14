# Visual Assistant for People with Visual Impairment

## Computer Vision: A Deep Learning Approach for Providing Walking Assistance to Visually Impaired Individuals

## Description

This project focuses on developing a computer vision-based assistance system for visually impaired individuals. It uses deep learning models to detect objects, estimate depth, track objects and identify colours in real-time camera feeds.

The project explores different YOLO architectures (YOLOv5, YOLOv6 and YOLOv7), Intel RealSense depth sensing, ONNX and TensorRT deployment.

An additional webcam-based implementation has been developed using YOLOv6 and MiDaS, which combines object detection, relative depth estimation and voice announcements to describe the surroundings.

## Preparing the Dataset

All models ([YOLOv5](https://github.com/ultralytics/yolov5), [YOLOv6](https://github.com/meituan/YOLOv6), [YOLOv7](https://github.com/WongKinYiu/yolov7)) were trained on a custom dataset consisting of the original COCO 2017 dataset with additional face annotations generated using the YOLOv5-Face model.

For this purpose, modifications were made to `test_widerface.py`, resulting in a custom script named `coco_annotate_faces_custom.py`. The modifications involved reading existing annotations from label text files and combining them with the newly generated face annotations.

To reproduce this:

1. Clone the [YOLOv5-Face repository](https://github.com/deepcam-cn/yolov5-face).
2. Follow the environment setup instructions.
3. Download the required model weights.

The script can then be executed as follows:

```bash
python coco_annotate_faces_custom.py \
    --weights 'yolov5-face model' \
    --conf-thres 0.3 \
    --device cpu \
    --augment \
    --save_folder 'annotations directory' \
    --dataset_folder 'COCO dataset path'
```

A confidence threshold of 0.3 was used in the original implementation.

## Model Training

YOLOv5, YOLOv6 and YOLOv7 models were trained and evaluated following the procedures provided in their respective repositories.

- [YOLOv5 - Train Custom Data](https://github.com/ultralytics/yolov5/wiki/Train-Custom-Data)
- [YOLOv6](https://github.com/meituan/YOLOv6)
- [YOLOv7](https://github.com/WongKinYiu/yolov7)

The Nano model variants were selected for their relatively lightweight architecture and suitability for edge-device deployment.

## PyTorch to ONNX and TensorRT Model Conversion

NVIDIA TensorRT allows deep learning models to be optimized for low-latency and high-throughput inference on supported NVIDIA hardware.

The models can be exported from PyTorch to ONNX format and subsequently converted to TensorRT.

References:

- [YOLOv5 ONNX Export](https://github.com/ultralytics/yolov5/issues/251)
- [YOLOv6 ONNX Export](https://github.com/meituan/YOLOv6/tree/main/deploy/ONNX)
- [TensorRT for YOLO Series](https://github.com/Linaom1214/TensorRT-For-YOLO-Series)
- [YOLOv7 TensorRT Colab Notebook](https://colab.research.google.com/github/WongKinYiu/yolov7/blob/main/tools/YOLOv7trt.ipynb)

## Setting Up Intel RealSense D435 Camera

The original implementation supports depth sensing using the Intel RealSense D435 camera.

1. Install [Intel RealSense SDK 2.0](https://dev.intelrealsense.com/docs/installation).
2. Install the Python wrapper:

```bash
pip install pyrealsense2
```

The [librealsense repository](https://github.com/IntelRealSense/librealsense/tree/jupyter) also provides Jupyter notebooks demonstrating camera alignment and depth estimation.

## Depth Estimation

The original RealSense-based implementation estimates object depth using depth values sampled from detected bounding boxes.

Using only the centre point of a bounding box can produce inaccurate measurements when the sampled depth value is zero or invalid.

To make the estimation more robust, multiple points are sampled within the bounding box. Invalid values are filtered, and a median-based selection approach is used to reduce the influence of unreliable depth measurements. The selected depth values are then averaged to obtain the final estimate.

### Additional Implementation: Monocular Depth Estimation Using MiDaS

A webcam-based depth estimation pipeline has also been implemented using [MiDaS](https://github.com/isl-org/MiDaS).

Unlike the RealSense approach, MiDaS estimates relative depth from a single RGB image and does not require a dedicated depth camera.

The implementation uses the `MiDaS_small` model and performs the following steps:

1. Captures a frame from the webcam.
2. Converts the frame from BGR to RGB.
3. Applies the required preprocessing.
4. Generates a depth prediction.
5. Resizes the depth map to match the original frame.
6. Samples relative depth values inside detected object bounding boxes.

The resulting depth information is used to categorize objects as relatively close, at a medium relative distance or farther away.

**Note:** MiDaS provides relative depth estimates and does not directly provide accurate physical distances in metres.

## Object Tracking

[Norfair](https://github.com/tryolabs/norfair) is used for real-time 2D object tracking.

The `Tracker` class updates object positions based on their bounding boxes.

A custom function, `convert_detections_to_norfair_detections`, converts YOLO detections into Norfair's `Detection` structure, including associated depth and/or colour information.

The standard visualization functions, `draw_boxes` and `draw_tracked_objects`, were also modified to display the detected and tracked objects.

## Colour Detection

Colour detection is performed using OpenCV by converting the preprocessed image into HSV format.

```python
hsv_image = cv2.cvtColor(
    img.transpose((1, 2, 0)),
    cv2.COLOR_BGR2HSV
)
```

The custom `det_cropped_bboxes_colors` function performs the following operations:

1. Crops the detected object's bounding box.
2. Separates the H, S and V channels.
3. Computes the mean saturation and value using `np.mean()`.
4. Calculates average hue using [circular statistics](http://mkweb.bcgsc.ca/color-summarizer/?faq#averagehue).
5. Applies predefined thresholds to determine the colour.

Since colour detection introduces additional computational overhead, a `show_color_flag` was added to the `BaseEngine` class to enable colour detection only when required.

## Webcam-Based AI Voice Assistant

An additional implementation has been developed to provide spoken descriptions of objects detected through a standard webcam.

This implementation combines YOLOv6, MiDaS and the built-in macOS text-to-speech functionality.

### Object Detection

The YOLOv6 Nano ONNX model (`yolov6n.onnx`) is used to detect objects in real-time webcam frames.

Inference is performed using ONNX Runtime with the CPU execution provider.

### Relative Depth Estimation

MiDaS processes the same webcam frame and generates a relative depth map. The predicted depth values are sampled within the bounding boxes returned by YOLOv6.

### Object Position

The centre of each bounding box is used to determine whether an object appears on the left, centre or right side of the camera frame.

### Voice Announcements

The detected object labels, positions and relative depth categories are combined into short descriptions.

The macOS built-in `say` command converts these descriptions into speech.

Example announcements:

- "Person ahead, relatively close."
- "Chair on your left, at a medium relative distance."
- "Car on your right, farther away."

The implementation also includes automatic announcements when the detected scene changes and a cooldown to reduce repetitive speech.

## Run Locally

### Requirements

The webcam-based implementation was tested on:

- macOS
- MacBook Air M1
- Python 3.11
- Built-in webcam

### Create and Activate Virtual Environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### Install Dependencies

```bash
python -m pip install --upgrade pip

pip install opencv-python numpy onnxruntime
pip install torch torchvision timm
```

### Run Object Detection

```bash
python run_webcam.py
```

### Run Depth Estimation

```bash
python depth_test.py
```

### Run the Complete Voice Assistant

```bash
python vision_assistant.py
```

The first MiDaS execution downloads the pretrained model weights, so an internet connection is required.

On macOS, camera permission must be enabled under **System Settings → Privacy & Security → Camera**.

### Keyboard Controls

| Key | Function |
|---|---|
| S | Repeat the current voice announcement |
| Q | Exit the application |

## Screenshots

### 1. YOLOv6 Object Detection
Real-time detection of objects with bounding boxes and confidence scores.

![YOLOv6 Object Detection](screenshots/yolov6-object-detection.png)

### 2. Live Webcam Detection
Real-time person detection using the webcam.

![Live Webcam Detection](screenshots/live-webcam-detection.png)

### 3. Project Structure
Overview of the project files and implementation.

![Project Structure](screenshots/project-structure.png)

### 4. MiDaS Relative Depth Estimation
Monocular depth estimation using MiDaS.

![MiDaS Relative Depth Estimation](screenshots/midas-relative-depth.png)

## Demo

### 5. Depth Estimation Demo

[Watch the Voice Assistant Demo](demo/voice-assistant-demo.mp4)

## Limitations

- MiDaS provides relative depth rather than calibrated distance measurements in metres.
- The webcam implementation currently uses macOS-specific voice output.
- Detection performance depends on lighting, camera quality and object visibility.
- NVIDIA TensorRT requires supported NVIDIA hardware.
- The current voice assistant is an experimental prototype and should not replace established mobility aids.

## References

- [YOLOv5](https://github.com/ultralytics/yolov5)
- [YOLOv6](https://github.com/meituan/YOLOv6)
- [YOLOv7](https://github.com/WongKinYiu/yolov7)
- [YOLOv5-Face](https://github.com/deepcam-cn/yolov5-face)
- [MiDaS](https://github.com/isl-org/MiDaS)
- [Norfair](https://github.com/tryolabs/norfair)
- [Intel RealSense](https://github.com/IntelRealSense/librealsense)
- [OpenCV](https://opencv.org/)
- [ONNX Runtime](https://onnxruntime.ai/)

