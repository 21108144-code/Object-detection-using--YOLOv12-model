from ultralytics import YOLO
import torch
import numpy as np
from typing import List, Tuple
import logging

class YOLOv12Detector:
    def __init__(self, model_path: str, conf_threshold: float = 0.35, use_half: bool = False):
        self.logger = logging.getLogger("YOLOv12_DeepSORT")
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.logger.info(f"Using device: {self.device}")
        
        try:
            self.model = YOLO(model_path)
            self.logger.info(f"Loaded YOLOv12 model from {model_path}")
        except Exception as e:
            self.logger.error(f"Failed to load model: {e}")
            raise e

        self.conf_threshold = conf_threshold
        self.use_half = use_half and self.device == 'cuda'
        
        if self.use_half:
            self.logger.info("Using FP16 inference")
            # Note: Ultralytics handles half precision internally when predicting if configured, 
            # but explicit conversion can be done if needed. 
            # For now we rely on the predict method arguments or internal handling.

    def detect(self, frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Detects objects in a frame.
        Returns:
            boxes: (N, 4) array of [x1, y1, x2, y2]
            scores: (N,) array of confidence scores
            class_ids: (N,) array of class IDs
        """
        results = self.model.predict(frame, conf=self.conf_threshold, verbose=False, half=self.use_half)
        
        if not results:
            return np.array([]), np.array([]), np.array([])

        result = results[0]
        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        class_ids = result.boxes.cls.cpu().numpy().astype(int)

        return boxes, scores, class_ids
