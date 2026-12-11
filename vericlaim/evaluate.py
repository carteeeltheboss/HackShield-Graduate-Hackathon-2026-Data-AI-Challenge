"""Measure fixture decisions, retrieval, document extraction and held-out OCR."""

import argparse
import os
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import psutil
from PIL import Image

from . import contract, pipeline
from .documents import extract_fields, ocr_words
from .evidence import ROOT, validate_decision
from .preprocessing import DATA, PROCESSED, read_json, save_json

RESULTS = ROOT / "results"
QUESTIONS = [
    ("Which section covers collision damage inside the policy dates?", "C-01"),
    ("Is an impact insured while the policy is active?", "C-01"),
    ("Can an engine breakdown without a crash be covered?", "C-02"),
    ("Which clause explains mechanical exclusions?", "C-02"),
    ("What documentation is needed when a claimant's evidence is missing?", "C-03"),
    ("Do absent receipts require a review?", "C-03"),
    ("What happens when claim facts disagree with the quote?", "C-04"),
    ("When do material contradictions require fraud review?", "C-04"),
    ("How is the deductible subtracted from the eligible repair amount?", "C-05"),
    ("Which excess reduces the payout?", "C-05"),
]


def timing(values):
    return {"mean_ms": float(np.mean(values)), "p95_ms": float(np.percentile(values, 95))}


def evaluate_retrieval():
    rows = []
    for query, expected in QUESTIONS:
        start = perf_counter()
        ranked = contract.retrieve(query)
        elapsed = (perf_counter() - start) * 1000
        ids = [row[0] for row in ranked]
        rows.append({"query": query, "expected": expected, "ranked": ids, "latency_ms": elapsed,
                     "exact_excerpts": all((row[2], row[3]) == contract.clauses()[row[0]] for row in ranked)})
    return {"queries": rows, "top1": sum(row["ranked"][:1] == [row["expected"]] for row in rows) / len(rows),
            "top3": sum(row["expected"] in row["ranked"] for row in rows) / len(rows),
            "exact_excerpt_passes": sum(row["exact_excerpts"] and bool(row["ranked"]) for row in rows),
            **timing([row["latency_ms"] for row in rows])}


def evaluate_decisions(repeats):
    expected = {item["claim_id"]: item for item in read_json(DATA / "synthetic-dataset/expected-results.json")}
    rows, timings, errors = [], defaultdict(list), Counter()
    example = {}
    for payload, folder in pipeline.samples().values():
        attachments = pipeline.sample_files(payload, folder)
        report = pipeline.process_claim(payload, attachments)
        decision = report["decision"]
        validate_decision(decision, report["evidence_store"])
        gold = expected.get(payload["claim_id"])
        rows.append({
            "claim_id": payload["claim_id"], "decision": decision["decision"], "route": decision["route"],
            "clause_ids": decision["clause_ids"], "risk": decision["fraud_risk"], "score": decision["fraud_score"],
            "eligible_amount_eur": decision["eligible_amount_eur"], "expected": gold,
            "required_clauses_present": set(gold["required_citations"]) <= set(decision["clause_ids"]) if gold else None,
            "citation_count": len(decision["citations"]),
        })
        if decision["decision"] == "covered" and not example:
            example = decision
        for _ in range(repeats):
            measured = pipeline.process_claim(payload, attachments)
            for stage, ms in measured["timings_ms"].items():
                timings[stage].append(ms)
            errors.update(measured["errors"])
    labelled = [row for row in rows if row["expected"]]
    score = lambda key, expected_key: sum(row[key] == row["expected"][expected_key] for row in labelled)
    assert example, "Expected at least one covered organizer case"
    save_json(RESULTS / "example-decision.json", example)
    return {"cases": rows, "decision_passes": score("decision", "coverage_decision"),
            "route_passes": score("route", "route"), "risk_passes": score("risk", "fraud_risk"),
            "clause_passes": sum(row["required_clauses_present"] for row in labelled),
            "contract_and_citation_validation_passes": len(rows), "fixture_count": len(labelled),
            "human_review_count": sum(row["route"] != "automatic" for row in labelled),
            "pipeline_errors_during_timing": dict(errors),
            "timing_repetitions_per_case": repeats, "stage_timing": {stage: timing(values) for stage, values in timings.items()}}


def word_matches(document):
    expected_words = [word for entity in document["form"] for word in entity["words"]]
    normalize = lambda value: re.sub(r"[^\w]", "", value).casefold()
    gold = [(normalize(word["text"]), word["box"]) for word in expected_words if normalize(word["text"])]
    start = perf_counter()
    with Image.open(DATA / document["image"]) as image:
        recognized = ocr_words(image)
    elapsed = (perf_counter() - start) * 1000
    candidates = defaultdict(list)
    for offset, (text, coords) in enumerate(gold):
        candidates[text].append((offset, coords))
    used = set()
    predictions = [row for row in recognized if normalize(row["text"])]
    for row in predictions:
        x = int(row["left"]) + int(row["width"]) / 2
        y = int(row["top"]) + int(row["height"]) / 2
        for offset, (x1, y1, x2, y2) in candidates[normalize(row["text"])]:
            if offset not in used and x1 <= x <= x2 and y1 <= y <= y2:
                used.add(offset)
                break
    return len(used), len(gold), len(predictions), elapsed


def evaluate_ocr():
    pages = read_json(PROCESSED / "funsd/testing_data.json")
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    with ThreadPoolExecutor(max_workers=4) as workers:
        counts = list(workers.map(word_matches, pages))
    matches, labels, predictions, times = zip(*counts)
    precision, recall = sum(matches) / sum(predictions), sum(matches) / sum(labels)
    return {"pages": len(counts), "true_words": sum(labels), "predicted_words": sum(predictions),
            "matched": sum(matches), "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall), **timing(times),
            "match": "equal normalized token, predicted center inside reference word box, one match per reference"}


def extraction_check():
    fields = extract_fields((DATA / "sample-claim/repair-estimate.txt").read_text(encoding="utf-8"))
    gold = {"amount_eur": 1850.0, "estimate_date": "2026-11-18", "vehicle": "modele fictif VC-01",
            "zone": "aile avant gauche et portiere avant gauche", "reference": "DEV-001"}
    return {"fields_expected": len(gold), "exact_matches": sum(fields.get(key) == value for key, value in gold.items())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=25)
    parser.add_argument("--skip-ocr", action="store_true")
    args = parser.parse_args()
    result = {"decisions": evaluate_decisions(args.repeats), "retrieval": evaluate_retrieval(),
              "estimate_extraction": extraction_check()}
    if not args.skip_ocr:
        result["ocr"] = evaluate_ocr()
    result["host"] = {"ram_gib": round(psutil.virtual_memory().total / 2**30, 2),
                      "disk_free_gib": round(psutil.disk_usage(str(ROOT)).free / 2**30, 2),
                      "logical_cpus": psutil.cpu_count(),
                      "evaluation_rss_mib": round(psutil.Process().memory_info().rss / 2**20, 1)}
    save_json(RESULTS / "pipeline-metrics.json", result)
    for source, filename in ((ROOT / "artifacts/vision/metrics.json", "vision-metrics.json"),
                             (ROOT / "artifacts/fraud/oracle.json", "fraud-oracle-metrics.json"),
                             (ROOT / "artifacts/fraud/claims2021.json", "fraud-claims2021-metrics.json")):
        if source.is_file():
            save_json(RESULTS / filename, read_json(source))
    cases = result["decisions"]["cases"]
    figure, ax = plt.subplots(figsize=(7, 2.8), layout="constrained")
    ax.barh([row["claim_id"] for row in cases], [row["score"] for row in cases], color="#356e83")
    ax.axvline(.6, color="#b7422f", linestyle="--", label="Fraud review threshold")
    ax.set(xlabel="Evidence risk score", xlim=(0, 1))
    ax.legend(loc="lower right")
    figure.savefig(RESULTS / "fixture-risk.png", dpi=125)
    plt.close(figure)
    print("Metrics:", RESULTS / "pipeline-metrics.json")


if __name__ == "__main__":
    main()
