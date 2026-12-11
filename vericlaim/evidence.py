"""Validate evidence before it crosses the decision boundary."""

import json
from decimal import Decimal
from pathlib import Path

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]
STORE_SCHEMA = Draft202012Validator(json.loads((ROOT / "contracts/evidence-store.schema.json").read_text()))
DECISION_SCHEMA = Draft202012Validator(json.loads((ROOT / "contracts/decision.schema.json").read_text()))


def evidence(key, source_type, claim, source_ref, confidence=1.0, **attributes):
    return {
        "evidence_id": f"ev-{key}", "source_type": source_type, "source_ref": source_ref,
        "claim": claim, "confidence": confidence, "attributes": attributes,
    }


def validate_store(store):
    STORE_SCHEMA.validate(store)
    ids = [item["evidence_id"] for item in store["evidences"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate evidence identifiers")
    index = {item["evidence_id"]: item for item in store["evidences"]}
    for item in index.values():
        for reference in item.get("attributes", {}).get("support", []):
            if reference not in index or reference == item["evidence_id"]:
                raise ValueError(f"Invalid evidence support reference: {reference}")
    return index


def validate_decision(decision, store):
    DECISION_SCHEMA.validate(decision)
    index = validate_store(store)
    if decision["claim_id"] != store["claim_id"]:
        raise ValueError("Decision and evidence refer to different claims")
    for reference in decision["citations"]:
        if reference not in index:
            raise ValueError(f"Unknown decision citation: {reference}")
    clauses = {index[ref]["attributes"]["clause_id"] for ref in decision["citations"]
               if "clause_id" in index[ref]["attributes"]}
    if clauses != set(decision["clause_ids"]):
        raise ValueError("Clause citations must point to the cited contract evidence")
    audit = index.get("ev-audit", {}).get("attributes", {})
    cited = set(decision["citations"])
    if not {"ev-audit", "ev-claim"} <= cited:
        raise ValueError("The decision must cite the claim and consistency review")
    if decision["fraud_score"] != store["fraud"]["score"] or decision["fraud_signals"] != store["fraud"]["signals"]:
        raise ValueError("Fraud output does not match the evidence assessment")
    if decision["decision"] == "covered":
        estimate_id, photo_id = audit.get("estimate_id"), audit.get("photo_id")
        if (not audit.get("can_approve") or not {"C-01", "C-05"} <= clauses
                or not {estimate_id, photo_id, "ev-policy"} <= cited):
            raise ValueError("Approval lacks required coverage, repair, or photo evidence")
        estimate = Decimal(str(index[estimate_id]["attributes"]["amount_eur"]))
        deductible = Decimal(str(index["ev-policy"]["attributes"]["deductible_eur"]))
        if decision["eligible_amount_eur"] != float(max(Decimal(0), estimate - deductible).quantize(Decimal(".01"))):
            raise ValueError("Compensation does not match the estimate and deductible")
    elif decision["decision"] == "not_covered":
        if not audit.get("excluded_mechanical") or "C-02" not in clauses or "ev-policy" not in cited:
            raise ValueError("Non-coverage lacks the supporting exclusion and policy")
    elif not ({"C-04"} if decision["route"] == "fraud_review" else {"C-03"}) <= clauses:
        raise ValueError("Human review must cite its applicable policy clause")
