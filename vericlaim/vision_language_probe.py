"""Offline VLM probe. Its answers are never added to a claim or an EvidenceStore."""

import argparse
import random
import re
from collections import defaultdict
from itertools import batched
from pathlib import Path
from time import perf_counter

import torch
from PIL import Image, ImageDraw

from .evidence import ROOT
from .final_vision_eval import CARD_ROOT, SHARED, name_for
from .preprocessing import PROCESSED, read_json, save_json
from .train_vision import iou
from .vision import default_checkpoint

CHOICES = {"A": "scratch", "B": "dent", "C": "glass shatter", "D": "lamp broken", "U": "uncertain"}


def proposals(count, checkpoint, device):
    from ultralytics import YOLO

    truth = read_json(PROCESSED / "cardd/val2017.json")
    names = {item["id"]: name_for(item["name"]) for item in truth["categories"]}
    annotations = defaultdict(list)
    for item in truth["annotations"]:
        if names[item["category_id"]] in SHARED:
            annotations[item["image_id"]].append(item)
    images = [item for item in truth["images"] if item["id"] in annotations]
    random.Random(702).shuffle(images)
    paths = {str((CARD_ROOT / "val2017" / item["file_name"]).resolve()): item for item in images[:100]}
    detector = YOLO(str(checkpoint))
    per_class = defaultdict(int)
    found = []
    stream = (result for chunk in batched(paths, 4)
              for result in detector.predict(list(chunk), device=device, imgsz=416, conf=.10,
                                             max_det=25, stream=True, verbose=False))
    for result in stream:
        if result.masks is None:
            continue
        metadata = paths[str(Path(result.path).resolve())]
        if result.orig_shape != (metadata["height"], metadata["width"]):
            continue
        for polygon, prediction in zip(result.masks.xy, result.boxes):
            bounds = prediction.xyxy[0].tolist()
            matches = []
            for annotation in annotations[metadata["id"]]:
                label = names[annotation["category_id"]]
                if per_class[label] >= 2:
                    continue
                x, y, width, height = annotation["bbox"]
                matches.append((iou(bounds, (x, y, x+width, y+height)), label))
            overlap, label = max(matches, default=(0, None))
            if overlap < .45 or len(polygon) < 3:
                continue
            photo = Image.fromarray(result.orig_img[:, :, ::-1].copy())
            mask = Image.new("L", photo.size)
            ImageDraw.Draw(mask).polygon([tuple(point) for point in polygon.tolist()], fill=255)
            view = Image.composite(photo, Image.new("RGB", photo.size, "#989898"), mask).crop(
                tuple(round(value) for value in bounds))
            view.thumbnail((384, 384))
            detected = name_for(result.names[int(prediction.cls.item())])
            found.append((view, label, detected))
            per_class[label] += 1
            break
        if len(found) == count:
            break
    return found


def main():
    from transformers import AutoModelForImageTextToText, AutoProcessor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default=ROOT / "artifacts/external-vision/smolvlm")
    parser.add_argument("--verify-crops", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(4)
    samples = proposals(args.verify_crops, default_checkpoint(), "0" if args.device == "cuda" else "cpu")
    processor = AutoProcessor.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=False)
    model = AutoModelForImageTextToText.from_pretrained(args.model_dir, torch_dtype=torch.float32,
                                                        local_files_only=True, trust_remote_code=False).to(args.device).eval()
    question = ("Only classify the highlighted vehicle damage crop. Answer with one letter only: "
                "A scratch, B dent, C broken glass, D broken lamp, U uncertain or not enough visible evidence.")
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    rows = []
    inputs = samples + [(Image.new("RGB", (164, 164), color), "uncertain", None) for color in ("#fff", "#929292")]
    for index, (image, label, detected) in enumerate(inputs, 1):
        start = perf_counter()
        encoded = processor(text=prompt, images=[image], return_tensors="pt").to(args.device)
        with torch.inference_mode():
            prediction = model.generate(**encoded, max_new_tokens=8, do_sample=False)
        response = processor.decode(prediction[0][encoded["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        match = re.fullmatch(r"([ABCDU])(?:[.])?", response, flags=re.I)
        answer = CHOICES[match[1].upper()] if match else None
        rows.append({"case": index, "reference": label, "segmentation_label": detected, "vlm_answer": answer,
                     "wall_ms": (perf_counter() - start) * 1000})
        print(index, label, detected, answer, flush=True)
    save_json(ROOT / "results/final-vlm-probe.json", {"checkpoint": "SmolVLM-256M-Instruct",
              "protocol": "CarDD validation, one matched detector crop per image, frozen image-only classifier, two blank controls",
              "crops": len(samples), "segmentation_correct": sum(label == detected for _, label, detected in samples),
              "vlm_correct": sum(row["reference"] == row["vlm_answer"] for row in rows[:len(samples)]),
              "blank_uncertain": sum(row["vlm_answer"] == "uncertain" for row in rows[len(samples):]),
              "rows": rows})


if __name__ == "__main__":
    main()
