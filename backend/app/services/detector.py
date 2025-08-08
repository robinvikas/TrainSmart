import os
import cv2
import numpy as np
from loguru import logger

MODEL_PATH = os.getenv("YOLO_MODEL_PATH", "/models/yolov8s.pt")

class DummyDetector:
    def detect_frame(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, th = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
        cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets = []
        for c in cnts:
            x, y, w, h = cv2.boundingRect(c)
            if w * h < 25:
                continue
            dets.append([x, y, x+w, y+h, 0.9, 0])
        return dets

# Try to import ultralytics YOLO if available
try:
    from ultralytics import YOLO
    _has_ultralytics = True
except Exception as e:
    logger.info("ultralytics not available, using DummyDetector")
    _has_ultralytics = False

class YOLODetector:
    def __init__(self, model_path=None, device='cpu'):
        self.model_path = model_path or MODEL_PATH
        try:
            self.model = YOLO(self.model_path)
        except Exception as e:
            logger.error(f"Failed to load YOLO model at {self.model_path}: {e}")
            raise

    def detect_frame(self, frame):
        # ultralytics accept numpy arrays (BGR) and returns results
        try:
            results = self.model.predict(source=frame, imgsz=640, verbose=False)
            # results is list-like; take first
            r = results[0]
            dets = []
            # r.boxes.xyxy, r.boxes.conf, r.boxes.cls
            if hasattr(r, 'boxes') and len(r.boxes) > 0:
                for box in r.boxes:
                    xyxy = box.xyxy.cpu().numpy().tolist()[0] if hasattr(box.xyxy, 'cpu') else box.xyxy.numpy().tolist()[0]
                    conf = float(box.conf.cpu().numpy()[0]) if hasattr(box.conf, 'cpu') else float(box.conf.numpy()[0])
                    cls = int(box.cls.cpu().numpy()[0]) if hasattr(box.cls, 'cpu') else int(box.cls.numpy()[0])
                    x1, y1, x2, y2 = xyxy
                    dets.append([float(x1), float(y1), float(x2), float(y2), conf, cls])
            return dets
        except Exception as e:
            logger.error(f"YOLO detection failed: {e}")
            return []

def get_detector():
    if _has_ultralytics:
        try:
            return YOLODetector()
        except Exception:
            return DummyDetector()
    return DummyDetector()

def run_detection_on_video(video_path: str):
    cap = cv2.VideoCapture(video_path)
    tracks = []
    frame_idx = 0
    detector = get_detector()
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        dets = detector.detect_frame(frame)
        if dets:
            best = max(dets, key=lambda d: (d[2]-d[0]) * (d[3]-d[1]))
            x1, y1, x2, y2 = best[:4]
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            t = frame_idx / fps
            tracks.append({'x': cx, 'y': cy, 't': t})
        frame_idx += 1
    cap.release()
    return tracks
