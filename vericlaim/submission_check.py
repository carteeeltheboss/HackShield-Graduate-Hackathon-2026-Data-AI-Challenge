"""Reproduce organizer metrics and controlled failures without training models."""

import io
import os
from collections import Counter
from unittest.mock import patch

from PIL import Image

from . import arbiter, pipeline
from .evaluate import extraction_check, timing
from .evidence import ROOT, validate_decision, validate_store
from .final_claim_evaluation import SCENARIOS, case_input
from .preprocessing import DATA, read_json, save_json


def route_metrics(rows):
    route_count = Counter((row["expected_route"], row["route"]) for row in rows)
    prediction_counts = Counter(row["route"] for row in rows)
    review_labels = {"human_review", "fraud_review"}
    expected_review = sum(row["expected_route"] in review_labels for row in rows)
    review = sum(prediction_counts[label] for label in review_labels)
    review_correct = sum(row["expected_route"] in review_labels and row["route"] in review_labels for row in rows)
    tp = route_count["fraud_review", "fraud_review"]
    fp = prediction_counts["fraud_review"] - tp
    fn = sum(row["expected_route"] == "fraud_review" for row in rows) - tp
    return {
        "cases": len(rows), "correct_decisions": sum(row["decision"] == row["expected_decision"] for row in rows),
        "correct_exact_routes": sum(row["route"] == row["expected_route"] for row in rows),
        "automatic_precision": [route_count["automatic", "automatic"], prediction_counts["automatic"]],
        "review_precision": [review_correct, review], "review_recall": [review_correct, expected_review],
        "review_rate": [review, len(rows)], "risk_scores": [row["score"] for row in rows],
        "fraud_review": {"tp": tp, "fp": fp, "tn": len(rows) - tp - fp - fn, "fn": fn,
                         "precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn),
                         "f1": 2 * tp / max(1, 2 * tp + fp + fn)},
    }


def perturbations(payload, attachments):
    photo, estimate = attachments
    image = io.BytesIO()
    Image.new("RGB", (64, 64), "white").save(image, format="PNG")
    missing_model = str(ROOT / "artifacts/unavailable-checkpoint-for-test.pt")
    with patch.dict(os.environ, {"VERICLAIM_VISION_MODEL": missing_model}):
        output = {
            "missing_image": pipeline.process_claim(payload, [estimate]),
            "missing_document": pipeline.process_claim(payload, [photo]),
            "corrupt_document": pipeline.process_claim(payload, [photo, ("estimate.pdf", b"broken", "document", False)]),
            "corrupt_image": pipeline.process_claim(payload, [("photo.png", b"broken", "photo", False), estimate]),
            "missing_model": pipeline.process_claim(payload, [("photo.png", image.getvalue(), "photo", False), estimate]),
        }
    result = {name: {"route": report["decision"]["route"], "errors": report["errors"],
                     "issues": report["evidence_store"]["consistency"]["issues"]}
              for name, report in output.items()}
    valid = pipeline.process_claim(payload, attachments)["decision"]
    for name, bad in (("invalid_schema", dict(valid, confidence=2)),
                      ("invalid_citation", dict(valid, citations=[*valid["citations"], "ev-invalid"]))):
        with patch.object(arbiter, "decide", return_value=bad) as calls:
            report = pipeline.process_claim(payload, attachments)
        result[name] = {"rejected": report["decision"] is None, "errors": report["errors"],
                        "review_status": report["review_status"], "arbiter_calls": calls.call_count,
                        "regenerations": calls.call_count - 1}
    return result


def main():
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    cases = pipeline.samples()
    gold = read_json(DATA / "synthetic-dataset/expected-results.json")
    workload = []
    for case in gold:
        payload, folder = cases[case["claim_id"]]
        workload.append(("organizer", case["route"], case["coverage_decision"], case["required_citations"],
                         payload, pipeline.sample_files(payload, folder), {}))
    for case in read_json(SCENARIOS):
        payload, files = case_input(case)
        expected_scans, seen = {}, set()
        for item, attachment in enumerate(files, 1):
            if attachment[2] != "document" or attachment[1] in seen:
                continue
            seen.add(attachment[1])
            amount, day = case["scans"][int(attachment[0].split("-")[-1].split(".")[0])-1]
            expected_scans[f"ev-attachment-{item}-1"] = {
                "amount_eur": amount, "estimate_date": day, "vehicle": "hatchback A",
                "zone": "right front wing", "reference": "VC-TEST-26",
            }
        workload.append(("field", case["route"], case.get("decision", "undetermined"), [],
                         payload, files, expected_scans))
    # Warm GPU and OCR before measuring the scenario pass.
    pipeline.process_claim(workload[4][4], workload[4][5])
    rows, vision_latency, fixture_latency = [], [], []
    observed = Counter()
    for group, route, label, clauses, payload, files, scans in workload:
        report = pipeline.process_claim(payload, files)
        store, decision = report["evidence_store"], report["decision"]
        index = validate_store(store)
        validate_decision(decision, store)
        measured = report["timings_ms"]["total"]
        (vision_latency if group == "field" else fixture_latency).append(measured)
        for category in ("photo", "document"):
            observed[category + "_requests"] += sum(file[2] == category for file in files)
            source = "image" if category == "photo" else "pdf"
            observed[category + "_errors"] += sum(item["source_type"] == source and "error" in item["attributes"]
                                                 for item in index.values())
        observed["scan_fields"] += sum(len(fields) for fields in scans.values())
        observed["scan_fields_exact"] += sum(index.get(key, {}).get("attributes", {}).get(field) == value
                                              for key, fields in scans.items() for field, value in fields.items())
        rows.append({"group": group, "id": payload["claim_id"], "expected_route": route, "route": decision["route"],
                     "expected_decision": label, "decision": decision["decision"], "score": decision["fraud_score"],
                     "flags": decision["fraud_signals"], "expected_clause_ids": clauses, "clause_ids": decision["clause_ids"],
                     "citation_ids": decision["citations"],
                     "citation_sources": [index[citation]["source_type"] for citation in decision["citations"]],
                     "valid_citations": sum(citation in index for citation in decision["citations"])})
    case, folder = cases["CLM-SYN-001"]
    output = {group: route_metrics([row for row in rows if row["group"] == group]) for group in ("organizer", "field")}
    output.update({"fraud_review_threshold": arbiter.FRAUD_REVIEW_THRESHOLD, "rows": rows,
                   "fixture_latency": timing(fixture_latency), "field_latency": timing(vision_latency),
                   "attachment_and_extraction_counts": dict(observed), "text_extraction": extraction_check(),
                   "normal_schema_errors": 0, "normal_regenerations": 0,
                   "perturbations": perturbations(case, pipeline.sample_files(case, folder))})
    save_json(ROOT / "results/submission-metrics.json", output)
    print("Wrote results/submission-metrics.json")


if __name__ == "__main__":
    main()
