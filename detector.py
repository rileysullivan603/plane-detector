"""Shared YOLO plane-detection logic used by both the web app and the CLI.

Two models run side by side and their boxes are merged:
  - the custom "aerial" model, fine-tuned on top-down satellite imagery
  - a stock COCO-pretrained YOLO, restricted to its "airplane" class, which
    covers ordinary photos (side views, planes in the sky, at the gate) that
    the satellite-only training data never shows
"""

import os

import cv2
import numpy as np
import torch
from torchvision.ops import nms
from ultralytics import YOLO

# Only point this at a new run once it has finished and evaluate.py shows it
# beats the current model; training writes best.pt after the very first epoch.
AERIAL_MODEL_PATH = os.path.join("my_model", "train_v2", "weights", "best.pt")
GENERAL_MODEL_PATH = "yolo11m.pt"
COCO_AIRPLANE_CLASS = 4

DEFAULT_CONF = 0.25
DEFAULT_IOU = 0.5


def _train_imgsz(model, fallback=640):
    """Image size the model was trained at; inferring at a different size hurts accuracy."""
    args = getattr(model, "ckpt", None) or {}
    imgsz = (args.get("train_args") or {}).get("imgsz")
    return int(imgsz) if isinstance(imgsz, (int, float)) else fallback


class PlaneDetector:
    def __init__(self, aerial_path=None, general_path=GENERAL_MODEL_PATH,
                 conf=DEFAULT_CONF, iou=DEFAULT_IOU, use_general=True):
        self.aerial_path = aerial_path or AERIAL_MODEL_PATH
        if not os.path.exists(self.aerial_path):
            raise FileNotFoundError(f"Aerial weights not found at '{self.aerial_path}'.")
        self.aerial = YOLO(self.aerial_path)
        self.aerial_imgsz = _train_imgsz(self.aerial)

        self.general = YOLO(general_path) if use_general else None

        self.conf = conf
        self.iou = iou

    def _run(self, model, image, conf, imgsz, classes, source):
        result = model(image, conf=conf, imgsz=imgsz, classes=classes, verbose=False)[0]
        if result.boxes is None or len(result.boxes) == 0:
            return []
        return [
            (box.xyxy[0].tolist(), float(box.conf), source)
            for box in result.boxes
        ]

    def detect(self, image, conf=None):
        """Detect planes in a BGR image.

        Returns (detections, annotated_bgr_image).
        """
        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            raise ValueError("Invalid image: could not decode or empty frame.")
        conf = self.conf if conf is None else conf

        raw = self._run(self.aerial, image, conf, self.aerial_imgsz, None, "aerial")
        if self.general is not None:
            raw += self._run(self.general, image, conf, 640,
                             [COCO_AIRPLANE_CLASS], "general")

        detections = []
        if raw:
            boxes = torch.tensor([r[0] for r in raw], dtype=torch.float32)
            scores = torch.tensor([r[1] for r in raw], dtype=torch.float32)
            kept = []
            for i in nms(boxes, scores, self.iou).tolist():
                # IoU-based NMS misses one model's partial box (e.g. just the
                # tail) sitting inside the other model's full-plane box. Only
                # compare across models: within one model, a box inside another
                # is usually a real plane parked behind the one in front.
                if any(raw[k][2] != raw[i][2]
                       and _containment(boxes[i], boxes[k]) > 0.7 for k in kept):
                    continue
                kept.append(i)
                bbox, score, source = raw[i]
                detections.append({
                    "class": "airplane",
                    "confidence": score,
                    "bbox": bbox,
                    "source": source,
                })

        return detections, draw_detections(image, detections)

    def track(self, frame, conf=None, persist=True):
        """Detect + track with ByteTrack on the aerial model (stable IDs across frames)."""
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError("Invalid frame: could not decode or empty frame.")
        return self.aerial.track(
            frame,
            conf=self.conf if conf is None else conf,
            imgsz=self.aerial_imgsz,
            persist=persist,
            tracker="bytetrack.yaml",
            verbose=False,
        )[0]


def _containment(inner, outer):
    """Fraction of `inner`'s area that lies inside `outer`."""
    w = (torch.min(inner[2], outer[2]) - torch.max(inner[0], outer[0])).clamp(min=0)
    h = (torch.min(inner[3], outer[3]) - torch.max(inner[1], outer[1])).clamp(min=0)
    area = (inner[2] - inner[0]) * (inner[3] - inner[1])
    return float(w * h / area) if area > 0 else 0.0


def draw_detections(image, detections):
    out = image.copy()
    thickness = max(1, round(min(out.shape[:2]) / 300))
    font_scale = max(0.4, min(out.shape[:2]) / 900)
    for det in detections:
        x1, y1, x2, y2 = (int(v) for v in det["bbox"])
        color = (60, 180, 255) if det["source"] == "aerial" else (90, 220, 90)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness + 1)
        label = f"plane {det['confidence']:.0%}"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        ty = max(y1, th + base + 2)
        cv2.rectangle(out, (x1, ty - th - base - 2), (x1 + tw + 2, ty), color, cv2.FILLED)
        cv2.putText(out, label, (x1 + 1, ty - base), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (0, 0, 0), thickness)
    return out


def decode_image_bytes(image_bytes):
    """Decode raw uploaded bytes into a BGR image, or None if invalid."""
    nparr = np.frombuffer(image_bytes, np.uint8)
    if nparr.size == 0:
        return None
    return cv2.imdecode(nparr, cv2.IMREAD_COLOR)
