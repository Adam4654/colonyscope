"""Unified inference pipeline: one Petri dish photo -> total colony count + position and species of each colony.

    detect (YOLO) -> filter boxes by confidence threshold -> crop each colony -> classify -> aggregate

Backend can be pt / onnx / trt. Detection is always handled by Ultralytics: it loads .pt, .onnx and .engine directly,
and all three use the same preprocessing (letterbox resize) and postprocessing (NMS), so they are comparable.
Classification uses our own three backends in classifiers.py.
"""
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ..config import PROJECT_ROOT
from .classifiers import load_classifier
from .preprocess import crops_to_array

COLORS = ["lime", "cyan", "blue", "magenta", "red", "yellow", "orange", "white"]
DET_FILES = {"pt": "counter.pt", "onnx": "counter.onnx", "trt": "counter.engine"}


class ColonyPipeline:
    def __init__(self, backend="pt", models_dir=None, conf=None):
        from ultralytics import YOLO

        self.backend = backend
        self.models_dir = Path(models_dir) if models_dir else PROJECT_ROOT / "models"
        self.meta = json.loads((self.models_dir / "meta.json").read_text(encoding="utf-8"))
        self.det_cfg = self.meta["counter"]
        self.cls_cfg = self.meta["classifier"]
        self.conf = conf if conf is not None else self.det_cfg["conf"]
        self.classes = self.cls_cfg["classes"]
        self.detector = YOLO(str(self.models_dir / DET_FILES[backend]), task="detect")
        self.classifier = load_classifier(backend, self.models_dir)

    def __call__(self, image_path):
        t0 = time.perf_counter()
        img = Image.open(image_path).convert("RGB")
        r = self.detector.predict(img, imgsz=self.det_cfg["imgsz"], conf=self.conf,
                                  max_det=self.det_cfg["max_det"], rect=False, verbose=False)[0]
        # rect=False: by default .pt uses a "minimal padding" rectangular input based on the aspect ratio, while .onnx/.engine use a fixed square input.
        # Different input shapes give different detections; using a square for all makes the three backends comparable and matches deployment.
        boxes = r.boxes.xyxy.cpu().numpy()   # Ultralytics already maps them back to original image coordinates
        scores = r.boxes.conf.cpu().numpy()
        t1 = time.perf_counter()

        if len(boxes):
            x = crops_to_array(img, boxes, self.cls_cfg["size"], self.cls_cfg["pad"])
            logits = self.classifier(x)
            probs = np.exp(logits - logits.max(1, keepdims=True))
            probs /= probs.sum(1, keepdims=True)
            labels = probs.argmax(1)
        else:
            probs, labels = np.zeros((0, len(self.classes))), np.zeros(0, dtype=int)
        t2 = time.perf_counter()

        return {
            "image": str(image_path),
            "count": int(len(boxes)),
            "per_class": dict(Counter(self.classes[i] for i in labels)),
            "boxes": boxes, "scores": scores, "labels": labels, "probs": probs,
            "time_ms": {"detect": (t1 - t0) * 1000, "classify": (t2 - t1) * 1000},
        }

    def draw(self, result, max_side=1600):
        img = Image.open(result["image"]).convert("RGB")
        d = ImageDraw.Draw(img)
        w = max(2, img.width // 500)
        for b, k in zip(result["boxes"], result["labels"]):
            d.rectangle(b.tolist(), outline=COLORS[k % len(COLORS)], width=w)
        img.thumbnail((max_side, max_side))
        return img
