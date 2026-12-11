"""A deterministic decision function whose only input is the validated EvidenceStore."""

from decimal import Decimal

from .evidence import validate_decision, validate_store

FRAUD_REVIEW_THRESHOLD = .60


def decide(store):
    index = validate_store(store)
    by_kind = {}
    for item in index.values():
        kind = item["attributes"].get("kind")
        by_kind.setdefault(kind, []).append(item)
    audit = by_kind["audit"][0]
    claim = by_kind["claim"][0]
    attributes = audit["attributes"]
    clauses = {item["attributes"]["clause_id"]: item for item in index.values()
               if "clause_id" in item["attributes"]}
    result, route, amount = "undetermined", "human_review", None
    required = ["C-03"]
    selected = [claim, audit]
    explanation = "Review required. " + " ".join(store["consistency"]["issues"])
    confidence = .55
    if store["fraud"]["score"] >= FRAUD_REVIEW_THRESHOLD:
        route, required = "fraud_review", ["C-04"]
        if attributes["collision"] and attributes["active_collision"]:
            required.insert(0, "C-01")
            selected += by_kind.get("policy", [])
        explanation = "Material discrepancies require fraud review. " + " ".join(store["fraud"]["signals"])
    elif attributes["excluded_mechanical"]:
        result, route, required = "not_covered", "automatic", ["C-02"]
        selected += by_kind.get("policy", [])
        explanation = "The declared mechanical failure occurred without an insured collision and is excluded."
        confidence = .95
    elif attributes["can_approve"]:
        result, route, required = "covered", "automatic", ["C-01", "C-05"]
        selected += by_kind["policy"] + [index[attributes["estimate_id"]], index[attributes["photo_id"]]]
        estimate = Decimal(str(index[attributes["estimate_id"]]["attributes"]["amount_eur"]))
        deductible = Decimal(str(by_kind["policy"][0]["attributes"]["deductible_eur"]))
        amount = float(max(Decimal(0), estimate - deductible).quantize(Decimal(".01")))
        confidence = round(min(item["confidence"] for item in selected), 2)
        explanation = (f"The verified policy covers the collision. The EUR {estimate:.2f} repair estimate "
                       f"less the EUR {deductible:.2f} deductible leaves EUR {amount:.2f} eligible.")
    if not all(clause in clauses for clause in required):
        raise ValueError("Decision lacks required contract clause evidence")
    citations = [item["evidence_id"] for item in selected + [clauses[key] for key in required]]
    citations += attributes.get("support", [])
    decision = {
        "claim_id": store["claim_id"], "decision": result, "route": route,
        "fraud_score": store["fraud"]["score"], "fraud_risk": attributes["risk_level"],
        "fraud_signals": store["fraud"]["signals"], "eligible_amount_eur": amount,
        "citations": list(dict.fromkeys(citations)), "clause_ids": required, "confidence": confidence,
        "needs_human_review": route != "automatic", "explanation": explanation.strip(),
    }
    validate_decision(decision, store)
    return decision


def response_letter(decision):
    references = ", ".join(decision["clause_ids"])
    notice = ("A reviewer will assess the cited evidence before a final determination."
              if decision["needs_human_review"] else "This draft summarizes the decision for the submitted claim.")
    return (f"Subject: Auto claim {decision['claim_id']}\n\n"
            f"Dear claimant,\n\n{decision['explanation']}\n\n{notice}\n\n"
            f"Policy clauses: {references}\nEvidence: {', '.join(decision['citations'])}\n\n"
            "VeriClaim | Draft for insurer review\n")
