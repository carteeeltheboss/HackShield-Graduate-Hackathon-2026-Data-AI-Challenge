"""Train a bounded VehiDE segmentation run and evaluate cleaned official validation."""

import argparse
import json
import os
import random
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml
from PIL import Image, ImageDraw

from .evidence import ROOT
from .preprocessing import PROCESSED, read_json, save_json

OUTPUT = ROOT / "artifacts/vision"
DATASET = PROCESSED / "vehide"


def choose_rows(rows, limit, seed, balance=False):
    shuffled = rows[:]
    random.Random(seed).shuffle(shuffled)
    if not limit or len(rows) <= limit:
        return shuffled
    if not balance:
        return shuffled[:limit]
    counts = Counter(label for row in rows for label in row["classes"])
    chosen, seen = [], set()
    quota = max(1, limit // (len(counts) * 3))
    for label in sorted(counts, key=counts.get):
        selected = [row for row in shuffled if label in row["classes"] and row["image"] not in seen][:quota]
        chosen.extend(selected)
        seen.update(row["image"] for row in selected)
    chosen.extend(row for row in shuffled if row["image"] not in seen)
    return chosen[:limit]


def list_path(name, rows):
    path = DATASET / f"{name}.txt"
    path.write_text("\n".join("./" + row["image"] for row in rows), encoding="utf-8")
    return path.name


def choose_small_damage_rows(rows, limit):
    """Reserve half the batch source for small scratches and dents."""
    target_labels = {2, 5}
    candidates = choose_rows([row for row in rows if target_labels.intersection(row["classes"])], 3200, 72)

    def contains_small_damage(row):
        relative = Path(row["image"]).with_suffix(".txt")
        path = DATASET / Path("labels", *relative.parts[1:])
        for line in path.read_text(encoding="utf-8").splitlines():
            label, *coordinates = map(float, line.split())
            if label in target_labels and np.prod(np.ptp(np.array(coordinates).reshape(-1, 2), axis=0)) < .04:
                return True
        return False

    with ThreadPoolExecutor(max_workers=12) as readers:
        focused = [row for row, matches in zip(candidates, readers.map(contains_small_damage, candidates)) if matches]
    focused = focused[:limit // 2]
    chosen = {row["image"] for row in focused}
    fillers = choose_rows([row for row in rows if row["image"] not in chosen], limit - len(focused), 42, balance=True)
    return focused + fillers, len(focused)


def truth_for(path, width, height):
    relative = path.relative_to(DATASET).with_suffix(".txt")
    label_file = DATASET / Path("labels", *relative.parts[1:])
    targets = []
    for line in label_file.read_text(encoding="utf-8").splitlines():
        category, *coords = map(float, line.split())
        points = np.array(coords).reshape(-1, 2) * [width, height]
        targets.append((int(category), [*points.min(axis=0), *points.max(axis=0)]))
    return targets


def iou(box, target):
    x1, y1 = max(box[0], target[0]), max(box[1], target[1])
    x2, y2 = min(box[2], target[2]), min(box[3], target[3])
    overlap = max(0, x2 - x1) * max(0, y2 - y1)
    union = (box[2] - box[0]) * (box[3] - box[1]) + (target[2] - target[0]) * (target[3] - target[1]) - overlap
    return overlap / union if union else 0


def benchmark(model, rows, device, pretrained, output=OUTPUT):
    times, previews = [], {}
    proxies = {"car", "truck", "bus", "motorcycle"}
    matched_images = 0
    for index, row in enumerate(rows):
        path = DATASET / row["image"]
        with Image.open(path) as image:
            image = image.convert("RGB")
        targets = truth_for(path, image.width, image.height)
        started = perf_counter()
        result = model.predict(image, imgsz=416, device=device, conf=.25, max_det=30, verbose=False)[0]
        if index > 0:
            times.append((perf_counter() - started) * 1000)
        predictions = [(int(detection.cls.item()), detection.xyxy[0].tolist(), detection.conf.item())
                       for detection in result.boxes]
        if pretrained:
            predictions = [prediction for prediction in predictions if result.names[prediction[0]] in proxies]
        matched = any(iou(prediction, truth) >= .5 and (pretrained or predicted_cls == true_cls)
                      for predicted_cls, prediction, _ in predictions for true_cls, truth in targets)
        matched_images += matched
        if not pretrained and matched not in previews:
            previews[matched] = (image, targets, predictions, result.names)
    if previews:
        for matched, (image, targets, predictions, names) in previews.items():
            draw = ImageDraw.Draw(image)
            for cls, coords in targets:
                draw.rectangle(coords, outline="#72ff99", width=5)
                draw.text(coords[:2], f"GT {names[cls]}", fill="#72ff99", stroke_width=1, stroke_fill="black")
            for cls, coords, confidence in predictions:
                draw.rectangle(coords, outline="#ffc454", width=5)
                draw.text((coords[0], coords[1] + 14), f"{names[cls]} {confidence:.2f}",
                          fill="#ffc454", stroke_width=1, stroke_fill="black")
            # The VehiDE source overlay can include registration and contact details.
            draw.rectangle((0, 0, round(image.width * .35), round(image.height * .14)), fill="#20262d")
            image.thumbnail((950, 650))
            image.save(output / ("matched.jpg" if matched else "miss.jpg"), quality=84)
    return {"images": len(rows), "images_with_iou50_match": matched_images,
            "mean_ms": float(np.mean(times)), "p95_ms": float(np.percentile(times, 95)),
            "matching": "class-agnostic COCO vehicle boxes" if pretrained else "class-aware damage boxes"}


def scores(metrics, names):
    result = {"map50": float(metrics.map50), "map50_95": float(metrics.map),
              "precision": float(metrics.mp), "recall": float(metrics.mr), "per_class": {}}
    for offset, class_id in enumerate(metrics.ap_class_index):
        result["per_class"][names[int(class_id)]] = {
            "map50": float(metrics.ap50[offset]), "map50_95": float(metrics.ap[offset]),
            "precision": float(metrics.p[offset]), "recall": float(metrics.r[offset]),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--minutes", type=float, default=4.5)
    parser.add_argument("--train-images", type=int, default=1150, help="0 uses all training images")
    parser.add_argument("--validation-images", type=int, default=0, help="0 evaluates all clean validation images")
    parser.add_argument("--weights", default=str(OUTPUT / "yolo11n-seg.pt"))
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--train-size", type=int, default=416)
    parser.add_argument("--eval-size", type=int, default=416)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--refine", action="store_true", help="Continue from a damage checkpoint with gentle augmentation")
    parser.add_argument("--focus-small", action="store_true", help="Fine-tune on small scratch and dent instances")
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()

    import torch
    from ultralytics import YOLO

    device = args.device or ("0" if torch.cuda.is_available() else "cpu")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load((DATASET / "dataset.yaml").read_text(encoding="utf-8"))
    source_rows = read_json(DATASET / "train.json")
    focused = 0
    if args.focus_small and not args.evaluate_only:
        if not args.train_images:
            parser.error("--focus-small requires a positive --train-images budget")
        train_rows, focused = choose_small_damage_rows(source_rows, args.train_images)
    else:
        train_rows = choose_rows(source_rows, args.train_images, 42, balance=True)
    all_val = read_json(DATASET / "val.json")
    tune_rows = choose_rows(all_val, 220, 54)
    eval_rows = choose_rows(all_val, args.validation_images, 99)
    benchmark_rows = choose_rows(all_val, 64, 29)
    counts = Counter(label for row in train_rows for label in row["classes"])
    result = {"device": torch.cuda.get_device_name(int(device)) if device.isdigit() else device,
              "amp_requested": device != "cpu", "train_images": len(train_rows),
              "tuning_images": len(tune_rows), "evaluation_images": len(eval_rows),
              "train_size": args.train_size, "eval_size": args.eval_size,
              "small_damage_reserved": focused,
              "training_images_with_class": {config["names"][class_id]: count for class_id, count in counts.items()}}
    best = output / "best.pt"
    if args.evaluate_only and (output / "metrics.json").is_file():
        previous = read_json(output / "metrics.json")
        for key in ("train_images", "tuning_images", "training_images_with_class", "training_seconds", "baseline"):
            if key in previous:
                result[key] = previous[key]
    if not args.evaluate_only:
        model = YOLO(args.weights)
        if not (args.refine or args.focus_small):
            result["baseline"] = benchmark(model, benchmark_rows, device, pretrained=True, output=output)
        save_json(output / "metrics.json", result)
        config["train"] = list_path(f"{output.name}_train", train_rows)
        config["val"] = list_path(f"{output.name}_tune", tune_rows)
        train_config = DATASET / f"{output.name}_train.yaml"
        train_config.write_text(yaml.safe_dump(config), encoding="utf-8")
        start = perf_counter()
        augmentation = (dict(optimizer="AdamW", lr0=.0012, mosaic=.25, scale=.25, degrees=4,
                             translate=.08, close_mosaic=2, overlap_mask=False)
                        if args.refine else dict(close_mosaic=0))
        if args.focus_small:
            augmentation.update(optimizer="AdamW", lr0=.00045, warmup_epochs=.5, warmup_bias_lr=.00045,
                                mosaic=.10, scale=.15, degrees=3, translate=.06, close_mosaic=2,
                                overlap_mask=False, mask_ratio=2)
        model.train(data=str(train_config), imgsz=args.train_size, epochs=args.epochs, batch=args.batch,
                    device=device, amp=device != "cpu", workers=2 if os.name != "nt" else 0,
                    patience=2, seed=42, cache=False, plots=False, project=str(output), name="train",
                    exist_ok=True, time=args.minutes / 60 if args.minutes else None, save_period=1,
                    **augmentation)
        shutil.copy2(model.trainer.best, best)
        result["training_seconds"] = perf_counter() - start
        save_json(output / "metrics.json", result)

    model = YOLO(str(best))
    eval_config = DATASET / f"{output.name}_eval.yaml"
    config["train"] = "train.txt"
    config["val"] = list_path(f"{output.name}_eval", eval_rows)
    eval_config.write_text(yaml.safe_dump(config), encoding="utf-8")
    metrics = model.val(data=str(eval_config), imgsz=args.eval_size, batch=args.batch, device=device,
                        workers=0, plots=True, project=str(output), name="validation", exist_ok=True)
    result.update({"box": scores(metrics.box, model.names), "mask": scores(metrics.seg, model.names),
                   "validation_inference_ms_per_image": float(metrics.speed["inference"]),
                   "end_to_end_inference": benchmark(model, benchmark_rows, device, pretrained=False, output=output)})
    save_json(output / "metrics.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
