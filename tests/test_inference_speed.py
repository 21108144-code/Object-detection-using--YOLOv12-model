import time
import numpy as np
import cv2
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.detector import YOLOv12Detector
from src.tracker import ObjectTracker

def benchmark_fps():
    # Setup
    model_path = "yolov8n.pt" # Use a standard model
    try:
        detector = YOLOv12Detector(model_path)
    except:
        print("Model not found, skipping benchmark")
        return

    tracker = ObjectTracker()
    img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
    
    # Warmup
    for _ in range(5):
        detector.detect(img)
        
    # Benchmark
    start_time = time.time()
    num_frames = 50
    for _ in range(num_frames):
        boxes, scores, class_ids = detector.detect(img)
        tracker.update(boxes, scores, class_ids)
        
    end_time = time.time()
    fps = num_frames / (end_time - start_time)
    
    print(f"Benchmark FPS: {fps:.2f}")
    
    if fps < 10:
        print("WARNING: FPS is below 10")
    else:
        print("SUCCESS: FPS is above 10")

if __name__ == "__main__":
    benchmark_fps()
