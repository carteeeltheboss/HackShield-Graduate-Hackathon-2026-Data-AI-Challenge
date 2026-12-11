"""Prepare reproducible dataset views without editing source files."""

import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import yaml
from PIL import Image
from shapely import make_valid
from shapely.geometry import Polygon, box

from data.prepare_datasets import archive_files, check_images

from .evidence import ROOT
from .vision import LABELS

DATA = ROOT / "data"
PROCESSED = DATA / "processed"
SPLITS = {"train": ("image/image", "0Train_via_annos.json"),
          "val": ("validation/validation", "0Val_via_annos.json")}


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def duplicate_training_images():
    signatures = defaultdict(list)
    archive_path = DATA / "raw_download/archive.zip"
    if archive_path.is_file():
        with ZipFile(archive_path) as archive:
            for file, relative in archive_files(archive, None):
                if relative.suffix.lower() == ".jpg":
                    signatures[file.file_size, file.CRC].append(DATA / "vehide" / relative)
    else:
        for folder, _ in SPLITS.values():
            for path in (DATA / "vehide" / folder).glob("*.jpg"):
                signatures[path.stat().st_size].append(path)
    matches = defaultdict(list)
    for paths in signatures.values():
        if len(paths) > 1:
            for path in paths:
                matches[sha256(path.read_bytes()).digest()].append(path)
    excluded = set()
    for paths in matches.values():
        train = sorted(path for path in paths if path.parent.name == "image")
        if any(path.parent.name == "validation" for path in paths):
            excluded.update(train)
        else:
            excluded.update(train[1:])
    return excluded


def image_info(path, flagged):
    try:
        with Image.open(path) as image:
            if path in flagged:
                image.load()
            return image.size, ".png" if image.format == "PNG" else ".jpg"
    except OSError:
        return None


def yolo_polygon(region, width, height):
    points = np.array(list(zip(region["all_x"], region["all_y"])), dtype=float)
    if len(points) < 3 or not np.isfinite(points).all():
        return None, ()
    boundary = box(0, 0, width, height)
    polygon = Polygon(points)
    repaired = not polygon.is_valid
    if repaired:
        polygon = make_valid(polygon)
    clipped = not boundary.covers(polygon)
    if clipped:
        polygon = polygon.intersection(boundary)
    parts = list(polygon.geoms) if hasattr(polygon, "geoms") else [polygon]
    polygons = [part for part in parts if part.geom_type == "Polygon" and part.area >= 1]
    if not polygons:
        return None, ()
    largest = max(polygons, key=lambda part: part.area)
    coords = np.asarray(largest.exterior.coords[:-1]) / [width, height]
    details = tuple(flag for flag, yes in (("repaired", repaired), ("clipped", clipped),
                                         ("largest_exterior_only", len(polygons) > 1 or len(largest.interiors) > 0))
                    if yes)
    return " ".join(f"{value:.7f}" for value in coords.ravel()), details


def prepare_vehide():
    output = PROCESSED / "vehide"
    root = DATA / "vehide"
    excluded = duplicate_training_images()
    stats = {}
    class_ids = {label: offset for offset, label in enumerate(LABELS)}
    for split, (folder, annotation) in SPLITS.items():
        sources = read_json(root / annotation)
        paths = [root / folder / name for name in sorted(sources)]
        flagged = set(check_images(paths))
        totals, region_counts, image_rows = Counter(), Counter(), []
        images = output / "images" / split
        labels = output / "labels" / split
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=12) as readers:
            sizes = list(readers.map(lambda path: image_info(path, flagged), paths))
        for path, info in zip(paths, sizes):
            if info is None:
                totals["unreadable"] += 1
                continue
            if path in excluded:
                totals["duplicate_train_images"] += 1
                continue
            (width, height), extension = info
            lines, image_classes = [], set()
            totals["png_extensions_fixed"] += extension != path.suffix
            for region in sources[path.name]["regions"]:
                coords, details = yolo_polygon(region, width, height)
                if coords is None:
                    totals["discarded_regions"] += 1
                    continue
                totals.update(details)
                class_id = class_ids[region["class"]]
                lines.append(f"{class_id} {coords}")
                image_classes.add(class_id)
                region_counts[region["class"]] += 1
            target = images / (path.stem + extension)
            if not target.exists():
                os.link(path, target)
            label_file = labels / (path.stem + ".txt")
            label_file.write_text("\n".join(lines), encoding="utf-8")
            image_rows.append({"image": target.relative_to(output).as_posix(), "classes": sorted(image_classes)})
        manifest = output / f"{split}.json"
        save_json(manifest, image_rows)
        (output / f"{split}.txt").write_text("\n".join("./" + row["image"] for row in image_rows), encoding="utf-8")
        stats[split] = dict(totals, images=len(image_rows), instances=sum(region_counts.values()),
                            class_counts=dict(region_counts))
    config = {"path": output.as_posix(), "train": "train.txt", "val": "val.txt", "names": list(LABELS)}
    (output / "dataset.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return stats


def prepare_cardd():
    root = DATA / "cardd/CarDD_COCO"
    stats = {}
    for split in ("train2017", "val2017", "test2017"):
        coco = read_json(root / "annotations" / f"instances_{split}.json")
        images = {image["id"]: image for image in coco["images"]}
        categories = {item["id"] for item in coco["categories"]}
        valid = []
        for annotation in coco["annotations"]:
            image = images.get(annotation["image_id"])
            x, y, width, height = annotation["bbox"]
            if (image and annotation["category_id"] in categories and annotation["area"] > 0
                    and x >= 0 and y >= 0 and width > 0 and height > 0
                    and x + width <= image["width"] + .01 and y + height <= image["height"] + .01
                    and annotation["segmentation"] and all(len(coords) >= 6 and len(coords) % 2 == 0
                                                           for coords in annotation["segmentation"])):
                valid.append(annotation)
        save_json(PROCESSED / "cardd" / f"{split}.json", dict(coco, annotations=valid))
        stats[split] = {"images": len(images), "instances": len(valid), "discarded": len(coco["annotations"]) - len(valid)}
    return stats


def prepare_funsd():
    stats = {}
    for split in ("training_data", "testing_data"):
        root = DATA / "funsd" / split
        rows, invalid, bad_links = [], 0, 0
        for path in sorted((root / "annotations").glob("*.json")):
            with Image.open(root / "images" / f"{path.stem}.png") as image:
                width, height = image.size
            valid = []
            for entity in read_json(path)["form"]:
                x1, y1, x2, y2 = entity["box"]
                if (entity["label"] in {"header", "other", "question", "answer"}
                        and 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                    valid.append(entity)
                else:
                    invalid += 1
            ids = {entity["id"] for entity in valid}
            for entity in valid:
                links = [link for link in entity["linking"] if set(link) <= ids]
                bad_links += len(entity["linking"]) - len(links)
                entity["linking"] = links
            rows.append({"image": (root / "images" / f"{path.stem}.png").relative_to(DATA).as_posix(), "form": valid})
        save_json(PROCESSED / "funsd" / f"{split}.json", rows)
        stats[split] = {"pages": len(rows), "entities": sum(len(row["form"]) for row in rows),
                        "invalid_entities": invalid, "removed_link_entries": bad_links}
    return stats


ORACLE_FEATURES = ["Month", "WeekOfMonth", "DayOfWeek", "Make", "AccidentArea", "Age",
                   "BasePolicy", "VehicleCategory", "VehiclePrice", "Deductible",
                   "Days_Policy_Accident", "PastNumberOfClaims", "AgeOfVehicle"]
CLAIMS_FEATURES = ["age_of_driver", "safty_rating", "annual_income", "address_change_ind",
                   "accident_site", "past_num_of_claims", "age_of_vehicle", "vehicle_category",
                   "vehicle_price", "vehicle_color", "vehicle_weight"]


def prepare_fraud():
    oracle = pd.read_csv(DATA / "fraud_oracle/fraud_oracle.csv")
    oracle["Age"] = oracle["Age"].where(oracle["Age"].between(16, 100))
    oracle["Days_Policy_Accident"] = oracle["Days_Policy_Accident"].replace("none", np.nan)
    oracle_parts = {split: oracle[oracle["Year"].eq(year)][ORACLE_FEATURES + ["FraudFound_P"]]
                    for split, year in zip(("train", "validation", "test"), (1994, 1995, 1996))}
    folder = DATA / "claims_fraud_2021"
    claims = pd.read_csv(folder / "training data/training data.csv")
    unlabelled = pd.read_csv(folder / "test_2021.csv")
    for frame in (claims, unlabelled):
        frame["age_of_driver"] = frame["age_of_driver"].where(frame["age_of_driver"].between(16, 100))
        frame["annual_income"] = frame["annual_income"].where(frame["annual_income"].ge(0))
    dates = pd.to_datetime(claims["claim_date"], format="%m/%d/%Y")
    first, second = dates.quantile([.70, .85]).dt.normalize()
    masks = {"train": dates.le(first), "validation": dates.gt(first) & dates.le(second), "test": dates.gt(second)}
    claims_parts = {split: claims.loc[mask, CLAIMS_FEATURES + ["fraud"]] for split, mask in masks.items()}
    claims_parts["unlabelled"] = unlabelled[CLAIMS_FEATURES]
    stats = {}
    for name, target, splits in [("oracle", "FraudFound_P", oracle_parts), ("claims2021", "fraud", claims_parts)]:
        output = PROCESSED / "fraud" / name
        output.mkdir(parents=True, exist_ok=True)
        stats[name] = {}
        for split, frame in splits.items():
            frame.to_csv(output / f"{split}.csv", index=False)
            stats[name][split] = {"rows": len(frame), "positives": int(frame[target].sum()) if target in frame else None}
    stats["claims2021_cutoffs"] = [str(first.date()), str(second.date())]
    return stats
