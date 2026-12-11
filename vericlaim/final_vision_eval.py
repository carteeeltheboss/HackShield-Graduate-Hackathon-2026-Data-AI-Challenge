"""Evaluate locked models and explain missed or confused damage classes."""

import argparse
import copy
import io
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from hashlib import sha256
from itertools import batched
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image

from data.prepare_datasets import archive_files
from .evidence import ROOT
from .preprocessing import DATA, PROCESSED, read_json, save_json
from .train_vision import DATASET, choose_rows, iou

OUTPUT = ROOT / "results"
ARTIFACTS = ROOT / "artifacts"
CARD_ROOT = DATA / "cardd/CarDD_COCO"
SHARED = ("scratch", "dent", "glass shatter", "lamp broken")
ALIASES = {"tray son": "scratch", "mop lom": "dent", "vo kinh": "glass shatter",
           "be den": "lamp broken", "glass broken": "glass shatter",
           "broken glass": "glass shatter", "broken lamp": "lamp broken"}
MISSED = "unmatched"


def name_for(label):
    label = label.casefold().replace("_", " ").replace("-", " ")
    return ALIASES.get(label, label)


def lock_model():
    base = read_json(OUTPUT / "vision-refined-metrics.json")
    candidate = read_json(ARTIFACTS / "vision-final-candidate/metrics.json")
    if any(base[key] != candidate[key] for key in ("evaluation_images", "eval_size")):
        raise ValueError("Checkpoint comparison requires the same validation set and resolution")
    weak = ("mop_lom", "tray_son")
    def weak_ap(result):
        return float(np.mean([result["mask"]["per_class"][label]["map50"] for label in weak]))
    improve = candidate["mask"]["map50_95"] > base["mask"]["map50_95"] and weak_ap(candidate) > weak_ap(base)
    selected = ARTIFACTS / ("vision-final-candidate/best.pt" if improve else "vision-refined/best.pt")
    outcome = {"validation_images": base["evaluation_images"], "evaluation_size": base["eval_size"],
               "selection_rule": "Promote if overall mask mAP50-95 and mean dent/scratch mask AP50 both improve",
               "previous": base, "candidate": candidate, "selected": selected.relative_to(ROOT).as_posix(),
               "sha256": sha256(selected.read_bytes()).hexdigest(), "previous_weak_ap50": weak_ap(base),
               "candidate_weak_ap50": weak_ap(candidate)}
    save_json(OUTPUT / "final-model-selection.json", outcome)
    return outcome


def held_out_cardd():
    coco = read_json(PROCESSED / "cardd/test2017.json")
    # The earlier workflow smoke test opened the first sorted official test image.
    prior_smoke = min(path.name for path in (CARD_ROOT / "test2017").glob("*.jpg"))
    checks = defaultdict(list)
    for zip_name, wrapper, root in (
        ("archive.zip", None, DATA / "vehide"),
        ("CarDD_release.zip", "CarDD_release", DATA / "cardd"),
    ):
        with ZipFile(DATA / "raw_download" / zip_name) as archive:
            for member, relative in archive_files(archive, wrapper):
                if relative.suffix.lower() != ".jpg":
                    continue
                if root.name == "cardd" and relative.parts[0] != "CarDD_COCO":
                    continue
                checks[(member.file_size, member.CRC)].append(root / relative)
    exact_matches = set()
    for paths in checks.values():
        test = [path for path in paths if path.parent == CARD_ROOT / "test2017"]
        if not test or len(paths) < 2:
            continue
        other = [path for path in paths if path not in test]
        if other:
            fingerprints = {sha256(path.read_bytes()).digest() for path in other}
            exact_matches.update(path.name for path in test if sha256(path.read_bytes()).digest() in fingerprints)
    excluded = exact_matches | {prior_smoke}
    images = [image for image in coco["images"] if image["file_name"] not in excluded]
    ids = {image["id"] for image in images}
    coco["images"] = images
    coco["annotations"] = [item for item in coco["annotations"] if item["image_id"] in ids]
    audit = {"official_images": len(images) + len(excluded), "included_images": len(images),
             "excluded_prior_smoke": prior_smoke, "exact_cross_dataset_or_split_matches": sorted(exact_matches),
             "included_image_ids": sorted(ids)}
    return coco, audit


def vehide_coco(rows):
    """Build a small diagnostic COCO view from the images and normalized YOLO labels."""
    from .vision import LABELS

    categories = [{"id": offset, "name": name_for(label)} for offset, label in enumerate(LABELS, 1)]
    images, annotations = [], []
    for index, row in enumerate(rows, 1):
        relative = Path(row["image"])
        with Image.open(DATASET / relative) as image:
            width, height = image.size
        images.append({"id": index, "file_name": relative.as_posix(), "width": width, "height": height})
        annotation_file = DATASET / Path("labels", *relative.parts[1:]).with_suffix(".txt")
        for line in annotation_file.read_text(encoding="utf-8").splitlines():
            category, *coords = map(float, line.split())
            points = np.array(coords).reshape(-1, 2) * [width, height]
            x1, y1 = points.min(axis=0)
            x2, y2 = points.max(axis=0)
            x, y = points.T
            area = abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2
            annotations.append({"id": len(annotations) + 1, "image_id": index, "category_id": int(category) + 1,
                                "bbox": [x1, y1, x2-x1, y2-y1], "segmentation": [points.ravel().tolist()],
                                "area": float(area), "iscrowd": 0})
    return {"images": images, "annotations": annotations, "categories": categories}


def predict(checkpoint, truth, folder, allowed, device, size, batch):
    from pycocotools import mask
    from ultralytics import YOLO

    model = YOLO(str(checkpoint), task="segment")
    ids = {name_for(item["name"]): item["id"] for item in truth["categories"] if name_for(item["name"]) in allowed}
    images = {str((folder / item["file_name"]).resolve()): item for item in truth["images"]}
    start = perf_counter()
    stream = (result for chunk in batched(images, batch)
              for result in model.predict(list(chunk), imgsz=size, device=device, conf=.001,
                                          max_det=100, stream=True, verbose=False))
    predictions = []
    for result in stream:
        image = images[str(Path(result.path).resolve())]
        if result.masks is None:
            continue
        for region, detection in zip(result.masks.xy, result.boxes):
            label = name_for(result.names[int(detection.cls.item())])
            if label not in ids or len(region) < 3:
                continue
            x1, y1, x2, y2 = detection.xyxy[0].tolist()
            height, width = result.orig_shape
            # CarDD metadata supplies the evaluation frame. Rescale if the decoder differs.
            sx, sy = image["width"] / width, image["height"] / height
            region = (region * [sx, sy]).ravel().tolist()
            encoded = mask.merge(mask.frPyObjects([region], image["height"], image["width"]))
            encoded["counts"] = encoded["counts"].decode("ascii")
            predictions.append({"image_id": image["id"], "category_id": ids[label],
                                "bbox": [x1*sx, y1*sy, (x2-x1)*sx, (y2-y1)*sy],
                                "segmentation": encoded, "score": float(detection.conf.item())})
    return predictions, (perf_counter() - start) / len(images) * 1000


def coco_metrics(truth, predictions, allowed):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    ground = COCO()
    ground.dataset = dict(truth, info={})
    labels = {item["id"]: name_for(item["name"]) for item in truth["categories"] if name_for(item["name"]) in allowed}
    output = {}
    # loadRes computes annotation areas from boxes when they are present.
    # Strip them for mask scoring so predicted mask areas use the masks.
    with redirect_stdout(io.StringIO()):
        ground.createIndex()
        for task in ("bbox", "segm"):
            proposed = ([{key: value for key, value in row.items() if key != "bbox"} for row in predictions]
                        if task == "segm" else copy.deepcopy(predictions))
            if not proposed:
                output[task] = {"map50": 0., "map50_95": 0., "per_class": {label: {"ap50": 0., "ap50_95": 0.}
                                                                          for label in labels.values()}}
                continue
            evaluator = COCOeval(ground, ground.loadRes(proposed), task)
            evaluator.params.catIds = sorted(labels)
            evaluator.evaluate()
            evaluator.accumulate()
            evaluator.summarize()
            precision = evaluator.eval["precision"]
            per_class = {}
            for offset, category in enumerate(evaluator.params.catIds):
                table = precision[:, :, offset, 0, 2]
                per_class[labels[category]] = {
                    "ap50": float(table[0][table[0] >= 0].mean()), "ap50_95": float(table[table >= 0].mean())}
            output[task] = {"map50": float(evaluator.stats[1]), "map50_95": float(evaluator.stats[0]),
                            "per_class": per_class}
    return output


def confusion(truth, predictions, allowed, threshold=.25):
    names = {item["id"]: name_for(item["name"]) for item in truth["categories"]}
    sizes = {item["id"]: item["width"] * item["height"] for item in truth["images"]}
    actual, observed = defaultdict(list), defaultdict(list)
    matrix, area = defaultdict(Counter), defaultdict(Counter)
    for row in truth["annotations"]:
        if names[row["category_id"]] in allowed and not row["iscrowd"]:
            actual[row["image_id"]].append(row)
    for row in predictions:
        if row["score"] >= threshold:
            observed[row["image_id"]].append(row)
    for image_id in sizes:
        targets, matches = actual[image_id], {}
        for prediction in sorted(observed[image_id], key=lambda row: -row["score"]):
            label = names[prediction["category_id"]]
            px, py, pw, ph = prediction["bbox"]
            pair = (-1, 0.)
            for index, target in enumerate(targets):
                if index in matches:
                    continue
                x, y, w, h = target["bbox"]
                overlap = iou((px, py, px+pw, py+ph), (x, y, x+w, y+h))
                if overlap > pair[1]:
                    pair = index, overlap
            if pair[1] >= .5:
                matches[pair[0]] = label
            else:
                matrix[MISSED][label] += 1
        for index, target in enumerate(targets):
            label = names[target["category_id"]]
            detected = matches.get(index, MISSED)
            matrix[label][detected] += 1
            group = "small_bbox_lt_4pct" if target["bbox"][2] * target["bbox"][3] < .04 * sizes[image_id] else "other"
            area[group]["targets"] += 1
            area[group]["correct"] += detected == label
    return {"threshold": threshold, "iou": .5, "truth_to_prediction": dict(matrix), "size_groups": dict(area)}


def development_sample():
    rows = read_json(DATASET / "val.json")
    tuning = {row["image"] for row in choose_rows(rows, 220, 54)}
    return vehide_coco(choose_rows([row for row in rows if row["image"] not in tuning], 100, 88))


def benchmark_external(path, development):
    external_predictions, external_ms = predict(path, development, DATASET, SHARED, "cpu", 640, 1)
    result = {"artifact_sha256": sha256(path.read_bytes()).hexdigest(), "images": len(development["images"]),
              "colcar_onnx_at_640": {"wall_ms_per_image": external_ms,
                                    **coco_metrics(development, external_predictions, SHARED)}}
    save_json(OUTPUT / "external-damage-benchmark.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external", type=Path, help="Optional pinned ColCar ONNX checkpoint")
    parser.add_argument("--external-only", action="store_true", help="Benchmark ColCar on development before checkpoint selection")
    parser.add_argument("--lock-only", action="store_true")
    args = parser.parse_args()
    if args.external_only:
        if not args.external:
            parser.error("--external-only requires --external")
        print(benchmark_external(args.external, development_sample()))
        return
    selection = lock_model()
    if args.lock_only:
        print(selection["selected"])
        return
    selected = ROOT / selection["selected"]
    prior = ARTIFACTS / "vision-refined/best.pt"
    coco, audit = held_out_cardd()
    results = {"selection": selection["selected"], "cardd_audit": audit, "compatible_classes": list(SHARED)}
    for name, checkpoint in dict(previous=prior, selected=selected).items():
        if name == "selected" and checkpoint == prior:
            results[name] = results["previous"]
            continue
        predictions, latency = predict(checkpoint, coco, CARD_ROOT / "test2017", SHARED, "0", 416, 8)
        results[name] = {"coco": coco_metrics(coco, predictions, SHARED),
                         "confusion": confusion(coco, predictions, SHARED), "wall_ms_per_image": latency}
        print(name, results[name]["coco"], flush=True)
    development = development_sample()
    all_classes = {name_for(item["name"]) for item in development["categories"]}
    predictions, _ = predict(selected, development, DATASET, all_classes, "0", 416, 8)
    results["vehide_error_sample"] = {"images": len(development["images"]),
                                      **confusion(development, predictions, all_classes)}
    if args.external:
        cached = OUTPUT / "external-damage-benchmark.json"
        external = read_json(cached) if cached.is_file() else {}
        if (external.get("artifact_sha256") != sha256(args.external.read_bytes()).hexdigest()
                or external.get("images") != len(development["images"])):
            external = benchmark_external(args.external, development)
        local_predictions, local_ms = predict(selected, development, DATASET, SHARED, "0", 640, 4)
        external["local_yolo_at_640"] = {"wall_ms_per_image": local_ms,
                                        **coco_metrics(development, local_predictions, SHARED)}
        results["external_development_comparison"] = external
    save_json(OUTPUT / "final-vision-evaluation.json", results)


if __name__ == "__main__":
    main()
