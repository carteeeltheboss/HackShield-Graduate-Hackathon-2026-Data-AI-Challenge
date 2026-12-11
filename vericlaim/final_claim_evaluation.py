"""Evaluate independently drafted routing scenarios with photos and scanned estimates."""

import json
from collections import Counter
from functools import cache

from .evidence import ROOT, validate_decision, validate_store
from .pipeline import process_claim
from .preprocessing import DATA, read_json, save_json
from .validate_workflows import scanned_estimate

SCENARIOS = ROOT / "tests/fixtures/final_claim_scenarios.json"


@cache
def scan(amount, day):
    return scanned_estimate(amount, day)


def case_input(case):
    payload = {"claim_id": case["id"], "domain": "auto",
               "policy_id": case.get("policy_id", "POL-SYN-AUTO-001"),
               "incident": {"type": case["incident_type"], "description": case["description"],
                            "date": case["date"], "vehicle": case.get("vehicle", "hatchback A")},
               "estimated_amount_eur": case["amount"]}
    if "declared_at" in case:
        payload["declared_at"] = case["declared_at"]
    attachments = []
    if "photo" in case:
        # Reserve CarDD test for the locked vision benchmark.
        photos = sorted((DATA / "cardd/CarDD_COCO/val2017").glob("*.jpg"))
        path = photos[17 + 31 * case["photo"]]
        attachments.append(("vehicle-overview.jpg", path.read_bytes(), "photo", False))
    for index, (amount, day) in enumerate(case["scans"], 1):
        attachments.append((f"garage-scan-{index}.pdf", scan(amount, day), "document", False))
    return payload, attachments


def main():
    rows = []
    for case in read_json(SCENARIOS):
        report = process_claim(*case_input(case))
        store = report["evidence_store"]
        validate_store(store)
        decision = report["decision"]
        validate_decision(decision, store)
        rows.append({
            "claim_id": case["id"], "scenario": case["scenario"], "expected_route": case["route"],
            "actual_route": decision["route"], "expected_decision": case.get("decision", "undetermined"),
            "actual_decision": decision["decision"], "score": decision["fraud_score"], "errors": report["errors"],
            "factors": decision["fraud_signals"], "citations": decision["citations"], "clauses": decision["clause_ids"],
            "extracted_amounts": [item["attributes"]["amount_eur"] for item in store["evidences"]
                                  if item["attributes"].get("kind") == "document"
                                  and item["attributes"].get("amount_eur") is not None],
            "latency_ms": report["timings_ms"]["total"],
        })
    confusion = Counter()
    for row in rows:
        needs_fraud_review = row["expected_route"] == "fraud_review"
        sent_to_fraud_review = row["actual_route"] == "fraud_review"
        confusion[("true_" if needs_fraud_review == sent_to_fraud_review else "false_")
                  + ("positive" if sent_to_fraud_review else "negative")] += 1
    result = {"routes_matched": sum(row["expected_route"] == row["actual_route"] for row in rows),
              "decisions_matched": sum(row["expected_decision"] == row["actual_decision"] for row in rows),
              "cases": len(rows), "valid_citation_sets": len(rows), "fraud_review_confusion": dict(confusion),
              "rows": rows}
    save_json(ROOT / "results/final-claim-evaluation.json", result)
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}, indent=2))


if __name__ == "__main__":
    main()
