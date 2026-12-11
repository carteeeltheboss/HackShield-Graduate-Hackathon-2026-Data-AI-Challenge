"""Reproduce real-input latency, unseen-case checks and retrieval comparisons."""

import argparse
import importlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .evidence import ROOT
from .evaluate import QUESTIONS, timing
from .preprocessing import read_json, save_json

OUTPUT = ROOT / "results"


def scanned_estimate(amount, estimate_date):
    paper = Image.new("RGB", (1090, 730), "#f5f5ef")
    draw = ImageDraw.Draw(paper)
    font = ImageFont.load_default(size=37)
    text = (f"North Garage - repair estimate\n\nReference: VC-TEST-26\nVehicle: hatchback A\n"
            f"Zone: right front wing\nEstimate date: {estimate_date}\nGrand Total: {amount} EUR")
    draw.multiline_text((60, 65), text, fill="#202020", font=font, spacing=12)
    scan = paper.rotate(.7, Image.Resampling.BICUBIC, fillcolor="#f5f5ef").filter(ImageFilter.GaussianBlur(.45))
    buffer = io.BytesIO()
    scan.save(buffer, "JPEG", quality=67)
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=736, height=493)
        page.insert_image(page.rect, stream=buffer.getvalue())
        return pdf.tobytes()


def cases():
    # Real held-out photos with invented declarations and repair estimates.
    photo_folder = ROOT / "data/vehide/validation/validation"
    cardd_folder = ROOT / "data/cardd/CarDD_COCO/test2017"
    images = [photo_folder / "01022020_104510image892040.jpg", next(iter(sorted(cardd_folder.glob("*.jpg"))))]
    if not images[0].is_file():
        raise FileNotFoundError("The prepared VehiDE validation photos are needed for the workflow benchmark")
    photos = [(f"vehicle-{offset}.jpg", path.read_bytes(), "photo", False) for offset, path in enumerate(images)]
    normal = ("scan.pdf", scanned_estimate(2250, "2026-10-12"), "document", False)
    conflict = ("scan.pdf", scanned_estimate(950, "2026-10-02"), "document", False)
    base = {"domain": "auto", "policy_id": "POL-SYN-AUTO-001",
            "incident": {"type": "collision", "date": "2026-10-10",
                         "description": "The vehicle hit a barrier on the right side.", "vehicle": "hatchback A"},
            "estimated_amount_eur": 2250}
    return [
        (dict(base, claim_id="UNSEEN-RASTER-01"), [photos[0], normal], "human_review"),
        (dict(base, claim_id="UNSEEN-CONFLICT-01", estimated_amount_eur=7400), [photos[1], conflict], "fraud_review"),
        (dict(base, claim_id="UNSEEN-MISSING-01"), [photos[1]], "human_review"),
        (dict(base, claim_id="UNSEEN-POLICY-01", policy_id="NEW-UNVERIFIED"), [photos[0], normal], "human_review"),
    ]


def summarize(report, expected):
    decision = report["decision"]
    items = report["evidence_store"]["evidences"]
    return {"claim_id": report["evidence_store"]["claim_id"], "expected_route": expected,
            "route": decision["route"] if decision else None, "fraud_score": decision["fraud_score"] if decision else None,
            "errors": report["errors"],
            "real_photo_instances": sum(len(item["attributes"].get("detections", [])) for item in items),
            "extracted_totals": [item["attributes"]["amount_eur"] for item in items
                                 if item["attributes"].get("kind") == "document" and "amount_eur" in item["attributes"]],
            "evidence_ids": len(items)}


def retrieval_report(module, cases):
    rows, times = [], []
    for question, expected in cases:
        start = perf_counter()
        found = module.retrieve(question)
        times.append((perf_counter() - start) * 1000)
        ids = [row[0] for row in found]
        rows.append({"question": question, "expected": expected, "ranked": ids,
                     "top1": ids[:1] == ([expected] if expected else []),
                     "top3": expected in ids if expected else not ids,
                     "exact_excerpts": all(module.clauses().get(row[0]) == (row[2], row[3]) for row in found)})
    return {"queries": rows, "top1": sum(row["top1"] for row in rows),
            "top3": sum(row["top3"] for row in rows),
            "exact_result_sets": sum(row["exact_excerpts"] and bool(row["ranked"]) for row in rows),
            **timing(times)}


def workflow_report(package, checkpoint, repeats, cold_repeats):
    os.environ["VERICLAIM_VISION_MODEL"] = str(checkpoint.resolve())
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    os.environ.setdefault("VERICLAIM_VISION_DEVICE", "0")
    samples = cases()
    cold = []
    for _ in range(cold_repeats):
        start = perf_counter()
        child = subprocess.run(
            [sys.executable, "-m", "vericlaim.validate_workflows", "--cold-child", "--package", package],
            cwd=ROOT, capture_output=True, encoding="utf-8", errors="replace", timeout=60, check=True)
        child_wall_ms = (perf_counter() - start) * 1000
        row = json.loads(next(line[10:] for line in child.stdout.splitlines() if line.startswith("BENCHMARK:")))
        cold.append(dict(row, process_wall_ms=child_wall_ms))
    module = importlib.import_module(f"{package}.pipeline")
    validator = importlib.import_module(f"{package}.evidence")
    outcomes = []
    for payload, files, expected in samples:
        report = module.process_claim(payload, files)
        validator.validate_decision(report["decision"], report["evidence_store"])
        outcomes.append(summarize(report, expected))
    elapsed = []
    stage = {}
    for index in range(repeats):
        payload, files, _ = samples[index % 2]
        start = perf_counter()
        report = module.process_claim(payload, files)
        elapsed.append((perf_counter() - start) * 1000)
        for name, ms in report["timings_ms"].items():
            stage.setdefault(name, []).append(ms)
    retrieval = importlib.import_module(f"{package}.contract")
    evaluation_questions = read_json(ROOT / "tests/fixtures/retrieval_questions.json")
    return {"checkpoint": str(checkpoint), "unseen_cases": outcomes, "cold_runs": cold,
            "warm_repeats": repeats, "warm": timing(elapsed),
            "warm_stages": {name: timing(values) for name, values in stage.items()},
            "retrieval_original": retrieval_report(retrieval, QUESTIONS),
            "retrieval_expanded": retrieval_report(retrieval, evaluation_questions)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", default="vericlaim")
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/vision/best.pt"))
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--cold-repeats", type=int, default=3)
    parser.add_argument("--label", choices=("before", "after"), default="after")
    parser.add_argument("--cold-child", action="store_true")
    args = parser.parse_args()
    if args.cold_child:
        payload, files, expected = cases()[0]
        start = perf_counter()
        module = importlib.import_module(f"{args.package}.pipeline")
        report = module.process_claim(payload, files)
        print("BENCHMARK:" + json.dumps({"request_plus_module_initialization_ms": (perf_counter() - start) * 1000,
                                          "stages_ms": report["timings_ms"],
                                          "case": summarize(report, expected)}))
    else:
        result = workflow_report(args.package, args.checkpoint, args.repeats, args.cold_repeats)
        save_json(OUTPUT / f"optimization-{args.label}.json", result)
        print(args.label, "warm ms:", result["warm"], "unseen:", result["unseen_cases"])


if __name__ == "__main__":
    main()
