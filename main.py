import argparse
import sys
import os
from src.inference import run_inference
from src.utils import setup_logger

def parse_args():
    parser = argparse.ArgumentParser(description="YOLOv12 + DeepSORT Object Detection & Tracking")
    
    parser.add_argument("--source", type=str, default="0", help="Video source: '0' for webcam, path to video file, or RTSP URL")
    parser.add_argument("--model-size", type=str, default="s", choices=["n", "s", "m", "l", "x"], help="YOLOv12 model size")
    parser.add_argument("--model-path", type=str, default=None, help="Path to custom model weights (overrides model-size)")
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold")
    parser.add_argument("--save-output", type=str, default="true", help="Save output video (true/false)")
    parser.add_argument("--display", type=str, default="true", help="Display output window (true/false)")
    parser.add_argument("--use-half", type=str, default="false", help="Use FP16 inference (true/false)")
    
    return parser.parse_args()

def main():
    args = parse_args()
    logger = setup_logger()
    
    # Convert string bools
    save_output = args.save_output.lower() == "true"
    display = args.display.lower() == "true"
    use_half = args.use_half.lower() == "true"
    
    # Construct model path
    if args.model_path:
        model_path = args.model_path
        if not os.path.exists(model_path):
            logger.warning(f"Custom model file not found: {model_path}. Ultralytics might try to download it.")
    else:
        model_path = f"yolov12{args.model_size}.pt"
        
        if not os.path.exists(model_path):
            # Try YOLO11 first
            model_path = f"yolo11{args.model_size}.pt"
            if not os.path.exists(model_path):
                logger.warning(f"Model yolo11{args.model_size}.pt not found. Falling back to yolov8{args.model_size}.pt")
                model_path = f"yolov8{args.model_size}.pt"
            else:
                 logger.info(f"Model yolov12{args.model_size}.pt not found. Using yolo11{args.model_size}.pt")
    
    logger.info(f"Starting YOLOv12 + DeepSORT with source: {args.source}")
    logger.info(f"Model: {model_path}, Conf: {args.conf}, Half: {use_half}")
    
    run_inference(
        source=args.source,
        model_path=model_path,
        conf_threshold=args.conf,
        use_half=use_half,
        save_output=save_output,
        display=display
    )

if __name__ == "__main__":
    main()
