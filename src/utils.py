import cv2
import numpy as np
import logging
import os
import time
from typing import List, Tuple, Dict

class FPSMeter:
    def __init__(self):
        self.prev_time = time.time()
        self.curr_time = 0
        self.fps = 0

    def update(self):
        self.curr_time = time.time()
        self.fps = 1 / (self.curr_time - self.prev_time)
        self.prev_time = self.curr_time
        return self.fps

def get_color(idx: int) -> Tuple[int, int, int]:
    """Generates a consistent color for a given ID."""
    np.random.seed(idx)
    color = np.random.randint(0, 255, size=3).tolist()
    return tuple(color)

def setup_logger(name: str = "YOLOv12_DeepSORT") -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    return logger

def ensure_dir(path: str):
    if not os.path.exists(path):
        os.makedirs(path)

def draw_text(img, text, pos, color=(255, 255, 255), bg_color=(0, 0, 0)):
    x, y = pos
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    cv2.rectangle(img, (x, y - h - 5), (x + w, y + 5), bg_color, -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
