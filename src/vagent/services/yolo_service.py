from __future__ import annotations
from typing import Dict, Any, Optional
from PIL import Image
from vagent.config import YOLO_MODEL, YOLO_CONF

_model = None

def get_yolo():
    global _model
    if _model is None:
        from ultralytics import YOLO  # lazy import (torch loads here)
        _model = YOLO(YOLO_MODEL)
    return _model

def detect_with_yolo(img: Image.Image, conf: float | None = None) -> Dict[str, Any]:
    model = get_yolo()
    confv = YOLO_CONF if conf is None else float(conf)
    results = model.predict(img, conf=confv, verbose=False)
    r0 = results[0]

    detections = []
    counting: Dict[str, int] = {}
    names = r0.names

    for box in r0.boxes:
        cls_id = int(box.cls[0])
        cls_name = names[cls_id]
        c = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        detections.append({"class": cls_name, "confidence": c, "bbox": [x1, y1, x2, y2]})
        counting[cls_name] = counting.get(cls_name, 0) + 1

    return {"counting": counting, "detections": detections, "conf": confv, "model": YOLO_MODEL}
