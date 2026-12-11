"""Compare locally available OCR alternatives on the same FUNSD test pages."""

import argparse
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from pathlib import Path

import numpy as np
from PIL import Image

from .documents import ocr_words
from .evidence import ROOT
from .preprocessing import DATA, PROCESSED, read_json, save_json


def words(text):
    return [re.sub(r"[^\w]", "", token).casefold() for token in text.split()
            if re.sub(r"[^\w]", "", token)]


def benchmark(pages, recognize, workers):
    def score(page):
        gold = Counter(token for entity in page["form"] for word in entity["words"] for token in words(word["text"]))
        with Image.open(DATA / page["image"]) as image:
            start = perf_counter()
            prediction = Counter(words(recognize(image)))
            ms = (perf_counter() - start) * 1000
        return sum((gold & prediction).values()), sum(gold.values()), sum(prediction.values()), ms

    with ThreadPoolExecutor(max_workers=workers) as pool:
        matched, expected, predicted, elapsed = zip(*pool.map(score, pages))
    count, truth, found = sum(matched), sum(expected), sum(predicted)
    return {"pages": len(pages), "matched_words": count, "reference_words": truth, "recognized_words": found,
            "precision": count / found if found else 0, "recall": count / truth,
            "f1": 2 * count / (found + truth), "mean_ms": float(np.mean(elapsed)),
            "p95_ms": float(np.percentile(elapsed, 95))}


def main():
    import os

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0, help="Use an evenly spaced subset of test pages")
    parser.add_argument("--rapid", action="store_true", help="Include the optional RapidOCR comparison")
    parser.add_argument("--output", type=Path, default=ROOT / "results/ocr-comparison.json")
    args = parser.parse_args()
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    pages = read_json(PROCESSED / "funsd/testing_data.json")
    if args.limit:
        pages = [pages[index] for index in np.linspace(0, len(pages) - 1, args.limit, dtype=int)]
    results = {}
    for psm in (11, 6, 3):
        results[f"tesseract_psm_{psm}"] = benchmark(
            pages, lambda image: " ".join(row["text"] for row in ocr_words(image, psm=psm)), 1)
        print(psm, results[f"tesseract_psm_{psm}"], flush=True)
    if args.rapid:
        try:
            import cv2
            from rapidocr_onnxruntime import RapidOCR

            cv2.setNumThreads(1)
            engine = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)

            def recognize(image):
                entries, _ = engine(np.asarray(image.convert("RGB"))[:, :, ::-1].copy(), use_cls=False)
                return " ".join(entry[1] for entry in entries or [])

            recognize(Image.new("RGB", (256, 128), "white"))
            results["rapidocr_onnx"] = benchmark(pages, recognize, 1)
            print("RapidOCR", results["rapidocr_onnx"], flush=True)
        except (ImportError, RuntimeError, OSError) as error:
            results["rapidocr_onnx"] = {"unavailable": str(error)}
    save_json(args.output, {
        "protocol": "Normalized word multiset overlap per page, official FUNSD test, serial CPU calls",
        "results": results,
    })


if __name__ == "__main__":
    main()
