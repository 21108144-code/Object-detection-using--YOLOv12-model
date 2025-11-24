# Real-Time Multi-Object Detection & Tracking System

## Overview
A modular, real-time computer vision system integrating state-of-the-art object detection with multi-object tracking. Designed for flexibility, it supports webcam, video file, and RTSP stream inputs, providing annotated video output with ID assignment and FPS monitoring.

## Model Used
-   **Primary**: YOLOv12 (via `ultralytics`)
-   **Fallbacks**: Automatically downgrades to YOLO11 or YOLOv8 if YOLOv12 weights are missing.
-   **Architecture**: Nano (n) to Extra Large (x) model sizes supported.

## Dataset
-   **Pre-trained**: COCO Dataset (80 classes including Person, Vehicle, Animal, etc.)
-   **Custom Training**: Not found in project files (Inference-only pipeline).

## Training Pipeline
-   **Status**: Not found in project files.
-   **Note**: The project relies on pre-trained weights (`.pt` files) loaded directly via the `ultralytics` library.

## Inference Pipeline
1.  **Input**: Captures frames from Webcam (0), Video File (`.mp4`), or RTSP Stream.
2.  **Detection**: `YOLOv12Detector` (wrapping `ultralytics.YOLO`) predicts bounding boxes, scores, and class IDs.
3.  **Tracking**: `ObjectTracker` (SORT algorithm) uses Kalman Filters to predict object positions and the Hungarian Algorithm (via `scipy`) to associate detections with existing tracks based on IOU.
4.  **Visualization**: Draws bounding boxes, unique IDs, and class names onto the frame.
5.  **Output**: Displays real-time window and optionally saves processed video to `outputs/output.mp4`.

## Achievements
-   **Robust Tracking**: Implemented stable ID assignment using Kalman Filtering to handle frame-to-frame object motion.
-   **Auto-Fallback**: Engineered a resilience mechanism to automatically switch model versions (v12 -> v11 -> v8) to ensure runtime stability.
-   **Hardware Acceleration**: Automatic CUDA (GPU) detection and FP16 (half-precision) inference support for optimized performance.
-   **Modular Design**: Clean separation of concerns (`detector`, `tracker`, `inference`, `utils`) for maintainability.

## How Gemini 3 Pro Was Used
Gemini 3 Pro acted as the lead AI Engineer to:
-   Architect the entire folder structure and module organization.
-   Write 100% of the source code, including the custom SORT tracker implementation.
-   Debug runtime errors (e.g., `numpy` compatibility, `opencv` GUI issues).
-   Implement the auto-fallback logic for model weights.
-   Generate comprehensive documentation and unit tests.

## Project Structure
```text
project/
├── main.py                # CLI Entry point
├── requirements.txt       # Dependencies
├── src/
│   ├── detector.py        # YOLO model wrapper
│   ├── tracker.py         # Kalman Filter + Hungarian Algo tracker
│   ├── inference.py       # Main processing loop
│   └── utils.py           # Logging and visualization helpers
├── tests/                 # Unit tests
└── outputs/               # Generated reports and videos
```

## Requirements
-   `ultralytics>=8.3.0`
-   `opencv-python`
-   `numpy` (Version < 2.0 required for compatibility)
-   `filterpy`
-   `lap`
-   `scipy` (Implicit dependency for linear assignment)

## Installation
1.  **Clone the repository**:
    ```bash
    git clone https://github.com/<username>/<repo_name>.git
    cd <repo_name>
    ```
2.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## How to Run

### Webcam Inference
```bash
python main.py --source 0 --model-size s --display true
```

### Video File Inference
```bash
python main.py --source path/to/video.mp4 --save-output true
```

### Use Custom Model
```bash
python main.py --source 0 --model-path yolov12s.pt
```

## Notes
-   **Weights**: The system attempts to load `yolov12{size}.pt`. If not found, it defaults to `yolo11{size}.pt` or `yolov8{size}.pt`, which are automatically downloaded by Ultralytics.
-   **Tracker**: The current implementation is a geometric SORT tracker (IOU + Kalman Filter). It does not use a deep appearance descriptor model (ReID), making it faster but potentially less robust to long-term occlusions compared to full DeepSORT.
-   **Compatibility**: `numpy` version must be pinned `<2.0` to avoid conflicts with `filterpy`.
