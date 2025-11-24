import cv2
import time
import os
import numpy as np
from src.detector import YOLOv12Detector
from src.tracker import ObjectTracker
from src.utils import FPSMeter, get_color, draw_text, ensure_dir
import logging

def run_inference(source, model_path, conf_threshold, use_half, save_output, display):
    logger = logging.getLogger("YOLOv12_DeepSORT")
    
    # Initialize Detector
    detector = YOLOv12Detector(model_path, conf_threshold, use_half)
    
    # Initialize Tracker
    tracker = ObjectTracker()
    
    # Initialize Video Capture
    if str(source).isdigit():
        source = int(source)
    
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        logger.error(f"Could not open video source: {source}")
        return

    # Video Writer Setup
    writer = None
    if save_output:
        ensure_dir("outputs")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps == 0: fps = 30
        save_path = os.path.join("outputs", "output.mp4")
        writer = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
        logger.info(f"Saving output to {save_path}")

    fps_meter = FPSMeter()
    
    class_counts = {}

    if display:
        cv2.namedWindow("YOLOv12 + DeepSORT", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("YOLOv12 + DeepSORT", 1024, 768)

    try:
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                logger.error("Failed to read frame")
                break
            
            frame_count += 1
            if frame_count % 30 == 0:
                logger.info(f"Processing frame {frame_count}")

            # Detection
            boxes, scores, class_ids = detector.detect(frame)

            # Tracking
            # Tracker expects [x1, y1, x2, y2, score]
            # We pass class_ids separately or handle them. 
            # The simple SORT implementation returns [x1, y1, x2, y2, id]
            # We need to associate class IDs back to tracks or just use detection class for now.
            # For simplicity in this pipeline, we will try to match tracks to detections to recover class ID.
            
            tracks = tracker.update(boxes, scores, class_ids)

            # Annotation
            for track in tracks:
                x1, y1, x2, y2, track_id, class_id = track
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                
                color = get_color(int(track_id))
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                class_name = detector.model.names[int(class_id)]
                label = f"ID: {int(track_id)} {class_name}"
                draw_text(frame, label, (x1, y1 - 10), color)

            # FPS
            fps = fps_meter.update()
            draw_text(frame, f"FPS: {fps:.2f}", (10, 30), (0, 255, 0))

            if save_output and writer:
                writer.write(frame)

            if display:
                cv2.imshow("YOLOv12 + DeepSORT", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    finally:
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        
        # Generate Report
        generate_report(fps_meter.fps, class_counts)

def generate_report(avg_fps, class_counts):
    report_path = os.path.join("outputs", "report.md")
    with open(report_path, "w") as f:
        f.write("# Inference Report\n\n")
        f.write(f"- **Average FPS**: {avg_fps:.2f}\n")
        f.write(f"- **GPU Usage**: Check system tools (not fully implemented in script)\n")
        f.write("\n## Class Counts\n")
        # Note: Class counting logic would need to be more robustly integrated with tracking to avoid double counting
        f.write("Not tracked in this version.\n")
