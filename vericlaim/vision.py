"""Damage inference from a locally trained model, plus organizer SVG descriptions."""

import os
import xml.etree.ElementTree as ET
from functools import cache
from pathlib import Path

from .documents import clean_image
from .evidence import ROOT

LABELS = {
    "be_den": "broken lamp", "mat_bo_phan": "missing part", "mop_lom": "dent",
    "rach": "tear", "thung": "puncture", "tray_son": "paint scratch", "vo_kinh": "broken glass",
}


@cache
def load_model(path):
    from ultralytics import YOLO

    return YOLO(str(path))


def default_checkpoint():
    folder = ROOT / "artifacts/vision"
    deployed = folder / "deployed.pt"
    return deployed if deployed.is_file() else folder / "best.pt"


def analyze_image(name, content, trusted_fixture=False):
    if Path(name).suffix.lower() == ".svg":
        if not trusted_fixture:
            raise ValueError("SVG is supported only for bundled illustrations")
        root = ET.fromstring(content)
        title = root.findtext("{*}title", "")
        description = root.findtext("{*}desc", "")
        text = f"{title}. {description}"
        lower = text.lower()
        view = next((label for label, token in (("front", "vue avant"), ("rear", "vue arriere"),
                                                ("side", "lateral")) if token in lower), None)
        return text, .95, {"method": "fixture_svg_metadata", "view": view,
                           "visible_damage": "sans dommage" not in lower, "detections": []}
    image = clean_image(content)
    path = Path(os.getenv("VERICLAIM_VISION_MODEL") or default_checkpoint())
    if not path.is_file():
        raise RuntimeError("Damage checkpoint is unavailable")
    prediction = load_model(path).predict(image, imgsz=416, conf=.45, max_det=12, verbose=False,
                                          device=os.getenv("VERICLAIM_VISION_DEVICE") or None)[0]
    detections = []
    for index, box in enumerate(prediction.boxes):
        label = prediction.names[int(box.cls.item())]
        coords = box.xyxyn[0].tolist()
        column = min(2, int(3 * (coords[0] + coords[2]) / 2))
        row = min(2, int(3 * (coords[1] + coords[3]) / 2))
        detections.append({
            "type": LABELS.get(label, label), "confidence": round(box.conf.item(), 3),
            "bbox_normalized": [round(value, 5) for value in coords],
            "location": f"{('upper', 'middle', 'lower')[row]} {('left', 'center', 'right')[column]} of image",
            "polygon_normalized": (prediction.masks.xyn[index][::max(1, len(prediction.masks.xyn[index]) // 100)]
                                   .round(4).tolist()) if prediction.masks is not None else [],
        })
    confidence = max((item["confidence"] for item in detections), default=0.0)
    return (f"Damage model found {len(detections)} instances above its confidence threshold.",
            confidence, {"method": "yolo_vehide", "detections": detections, "view": None,
                         "visible_damage": True if detections else None})
