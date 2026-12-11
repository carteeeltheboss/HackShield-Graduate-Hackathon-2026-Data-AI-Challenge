"""Audit converted polygons and compare detector operating points on the same images."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from shapely.geometry import Polygon, box

from .evidence import ROOT
from .preprocessing import DATA, SPLITS, read_json, save_json
from .train_vision import DATASET, choose_rows, iou, truth_for
from .vision import LABELS


def label_path(image):
    relative = Path(image).with_suffix(".txt")
    return DATASET / Path("labels", *relative.parts[1:])


def audit_conversion():
    counts = Counter()
    boundary = box(0, 0, 1, 1)
    for split, (_, source) in SPLITS.items():
        raw = read_json(DATA / "vehide" / source)
        rows = choose_rows(read_json(DATASET / f"{split}.json"), 140, 53)
        for row in rows:
            name = Path(row["image"]).with_suffix(".jpg").name
            with Image.open(DATASET / row["image"]) as image:
                size = np.array(image.size)
            converted = []
            counts["images_checked"] += 1
            for line in label_path(row["image"]).read_text(encoding="utf-8").splitlines():
                category, *coords = map(float, line.split())
                polygon = Polygon(np.array(coords).reshape(-1, 2))
                counts["converted_regions"] += 1
                if not polygon.is_valid or not boundary.covers(polygon) or not polygon.area:
                    counts["invalid_after_rounding"] += 1
                converted.append((int(category), polygon))
            for item in raw[name]["regions"]:
                points = np.column_stack((item["all_x"], item["all_y"])) / size
                if len(points) < 3:
                    continue
                polygon = Polygon(points)
                if polygon.is_valid and boundary.covers(polygon) and polygon.area * size.prod() >= 1:
                    counts["unchanged_eligible_regions"] += 1
                    label = list(LABELS).index(item["class"])
                    if any(category == label and candidate.is_valid and polygon.symmetric_difference(candidate).area < .00001
                           for category, candidate in converted):
                        counts["unchanged_matches"] += 1
    return dict(counts)


def operating_points(checkpoint, rows, size, device):
    from ultralytics import YOLO

    model = YOLO(str(checkpoint))
    thresholds = (.20, .30, .45, .70)
    totals = {threshold: Counter() for threshold in thresholds}
    times = []
    for index, row in enumerate(rows):
        path = DATASET / row["image"]
        with Image.open(path) as source:
            image = source.convert("RGB")
        targets = truth_for(path, image.width, image.height)
        started = perf_counter()
        result = model.predict(image, imgsz=size, device=device, conf=.19, max_det=30, verbose=False)[0]
        if index:
            times.append((perf_counter() - started) * 1000)
        detections = sorted([(int(box.cls.item()), box.xyxy[0].tolist(), box.conf.item()) for box in result.boxes],
                            key=lambda item: -item[2])
        for threshold, count in totals.items():
            used = set()
            count["target_objects"] += len(targets)
            for label, proposal, confidence in detections:
                if confidence < threshold:
                    continue
                count["predictions"] += 1
                best, overlap = max(((offset, iou(proposal, target)) for offset, (category, target) in enumerate(targets)
                                     if category == label and offset not in used), key=lambda pair: pair[1], default=(-1, 0))
                if overlap >= .5:
                    used.add(best)
                    count["matched_objects"] += 1
    return {
        "images": len(rows), "size": size, "mean_ms": float(np.mean(times)), "p95_ms": float(np.percentile(times, 95)),
        "points": {threshold: dict(count,
                                   precision=count["matched_objects"] / max(1, count["predictions"]),
                                   recall=count["matched_objects"] / count["target_objects"])
                   for threshold, count in totals.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--candidate", type=Path, default=ROOT / "artifacts/vision-refined/best.pt")
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    audit = audit_conversion()
    print("Conversion audit:", audit, flush=True)
    save_json(ROOT / "results/vision-conversion-audit.json", audit)
    if args.audit_only:
        return
    validation = read_json(DATASET / "val.json")
    tune = {row["image"] for row in choose_rows(validation, 220, 54)}
    rows = choose_rows([row for row in validation if row["image"] not in tune], 100, 65)
    results = {"baseline_416": operating_points(ROOT / "artifacts/vision/best.pt", rows, 416, args.device),
               "refined_416": operating_points(args.candidate, rows, 416, args.device),
               "refined_512": operating_points(args.candidate, rows, 512, args.device)}
    save_json(ROOT / "results/vision-operating-points.json", results)


if __name__ == "__main__":
    main()
