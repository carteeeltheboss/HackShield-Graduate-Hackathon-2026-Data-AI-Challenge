"""End-to-end claim processing. The arbiter receives only the finished evidence."""

import hashlib
import json
import re
from functools import cache
from pathlib import Path
from time import perf_counter

from jsonschema import ValidationError

from . import arbiter, contract, documents, vision
from .evidence import ROOT, evidence, validate_decision, validate_store

IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".webp", ".svg"}
DOCUMENT_TYPES = {".txt", ".pdf", ".png", ".jpg", ".jpeg", ".webp"}
MAX_FILE_BYTES = 12 * 1024 * 1024
MAX_ATTACHMENTS = 12
CLAUSE_QUERIES = (
    "collision damage coverage dates", "mechanical failure exclusion", "missing evidence requirement",
    "fraud review material contradictions", "deductible eligible amount",
)


@cache
def decision_clause_ids():
    return tuple(row[0] for text in CLAUSE_QUERIES for row in contract.retrieve(text, limit=1))


def samples():
    base = ROOT / "data/synthetic-dataset"
    cases = json.loads((base / "claims.json").read_text(encoding="utf-8"))
    demo_dir = ROOT / "data/sample-claim"
    demo = json.loads((demo_dir / "claim.json").read_text(encoding="utf-8"))
    return {case["claim_id"]: (case, folder) for case, folder in [(demo, demo_dir), *((c, base) for c in cases)]}


def sample_files(case, folder):
    files = []
    for entry in case["attachments"]:
        relative = entry["path"] if isinstance(entry, dict) else entry
        path = (folder / relative).resolve()
        if not path.is_relative_to(ROOT / "data"):
            raise ValueError("Sample attachment escapes data folder")
        kind = "photo" if path.suffix.lower() in IMAGE_TYPES else "document"
        files.append((path.name, path.read_bytes() if path.is_file() else None, kind, path.suffix.lower() == ".svg"))
    return files


def claim_facts(payload):
    payload = payload if isinstance(payload, dict) else {}
    incident = payload.get("incident")
    incident = incident if isinstance(incident, dict) else {}
    description = incident.get("description")
    description = description.strip()[:800] if isinstance(description, str) else ""
    affirmed = re.sub(r"\b(?:without|no|sans) (?:an? |insured )?(?:collision|impact|crash|choc)\b", "",
                      description, flags=re.I)
    described_collision = bool(re.search(r"\b(collision|choc|impact|crash|struck|hit)\b", affirmed, re.I))
    described_failure = bool(re.search(r"mechanical failure|engine failure|panne", description, re.I))
    incident_type = incident.get("type")
    if incident_type not in ("collision", "mechanical_failure"):
        if described_failure and not described_collision:
            incident_type = "mechanical_failure"
        elif described_collision:
            incident_type = "collision"
        else:
            incident_type = "unknown"
    expected_view = next((view for view, pattern in (
        ("front", r"front impact|front bumper|pare.chocs avant"), ("rear", r"rear impact|rear bumper|choc arriere"),
        ("side", r"lateral|side impact|portiere"),
    ) if re.search(pattern, description.lower())), None)
    claim_id = payload.get("claim_id")
    valid_id = isinstance(claim_id, str) and bool(re.fullmatch(r"[a-zA-Z0-9_.-]{1,80}", claim_id))
    raw_policy_id = payload.get("policy_id")
    policy = payload.get("policy")
    if not raw_policy_id and isinstance(policy, dict):
        raw_policy_id = policy.get("policy_id")
    value = payload.get("estimated_amount_eur", incident.get("estimated_amount_eur"))
    return {
        "claim_id": claim_id if valid_id else "unidentified",
        "input_valid": valid_id and payload.get("domain", "auto") == "auto",
        "incident_date": documents.read_date(incident.get("date")), "incident_type": incident_type,
        "description": description, "view": expected_view, "amount_eur": documents.read_amount(value),
        "type_conflict": ((incident_type == "mechanical_failure" and described_collision)
                          or (incident_type == "collision" and described_failure and not described_collision)),
        "declared_date": documents.read_date(str(payload.get("declared_at", ""))[:10]),
        "policy_id": raw_policy_id if isinstance(raw_policy_id, str) else None,
        "vehicle": incident.get("vehicle") if isinstance(incident.get("vehicle"), str) else None,
        "damage_type": incident.get("damage_type") if incident.get("damage_type") in vision.LABELS.values() else None,
    }


def attachment_evidence(position, attachment):
    name, content, kind, trusted = attachment
    name = Path(name).name
    suffix = Path(name).suffix.lower()
    key = f"attachment-{position}"
    source = "image" if kind == "photo" else "pdf"
    if content is None:
        return [evidence(key, source, "Attachment is missing.", name, 0, error="invalid_input")]
    if len(content) > MAX_FILE_BYTES or suffix not in (IMAGE_TYPES if kind == "photo" else DOCUMENT_TYPES):
        return [evidence(key, source, "Attachment type or size is unsupported.", name, 0, error="invalid_input")]
    if kind == "photo":
        text, confidence, attributes = vision.analyze_image(name, content, trusted)
        for index, detection in enumerate(attributes["detections"], 1):
            detection["source_ref"] = f"{name}#instance-{index}"
        return [evidence(key, "image", text, name, confidence, kind="photo", **attributes)]

    items = []
    for page, text, confidence in documents.document_pages(name, content):
        fields = documents.extract_fields(text)
        if fields:
            items.append(evidence(f"{key}-{page}", "pdf", "Extracted: " + ", ".join(fields),
                                  f"{name}#page={page}", confidence, kind="document", **fields))
    return items or [evidence(key, source, "No supported claim fields were extracted.", name, 0,
                              error="extraction_failed")]


def audit_evidence(items, claim, policy, duplicates):
    issues, factors, support = [], [], [claim["evidence_id"]]
    facts = claim["attributes"]
    photos = [item for item in items if item["attributes"].get("kind") == "photo"]
    docs = [item for item in items if item["attributes"].get("kind") == "document"]
    estimates = [item for item in docs if item["attributes"].get("amount_eur") is not None]
    chosen = max(estimates, key=lambda item: item["confidence"], default=None)
    photos_with_damage = [item for item in photos if item["attributes"]["visible_damage"] is True]
    photo = max(photos_with_damage, key=lambda item: item["confidence"], default=None)
    failed = [item for item in items if "error" in item["attributes"]]
    collision = facts["incident_type"] == "collision"
    day = facts["incident_date"]
    terms = policy["attributes"] if policy else {}
    active = bool(day and terms and terms["effective_from"] <= day <= terms["effective_to"])
    active_collision = active and "collision_damage" in terms["coverage"]
    if policy:
        support.append(policy["evidence_id"])

    def issue(text, *references, weight=0, category=None):
        if text not in issues:
            issues.append(text)
        ids = [item["evidence_id"] for item in references if item is not None]
        support.extend(ids)
        if weight:
            existing = next((factor for factor in factors if factor["reason"] == text), None)
            if existing:
                existing["support"] = list(dict.fromkeys(existing["support"] + ids))
            else:
                factors.append({"reason": text, "weight": weight, "support": ids, "category": category})

    if not facts["input_valid"] or not day or not facts["description"] or facts["incident_type"] == "unknown":
        issue("Claim identity, incident type, date or description needs verification.", claim)
    if facts["type_conflict"]:
        issue("The declared incident type differs from the description. Verify the cause of loss.", claim)
    if not policy:
        issue("No verified policy record is available for the declared policy ID.", claim)
    elif day and not active:
        issue("The incident date is outside the verified policy period.", claim, policy, weight=.35, category="timing")
    elif collision and not active_collision:
        issue("Collision coverage could not be established for this policy.", claim, policy)
    if collision and not chosen:
        issue("A readable repair estimate with a total is missing.", *failed)
    if collision and not photo:
        issue("The available photo evidence did not establish visible damage.", *photos, *failed)
    if collision and photo and photo["attributes"]["method"] == "yolo_vehide":
        if not any(detection["confidence"] >= .70 and detection["type"] == facts["damage_type"]
                   for detection in photo["attributes"]["detections"]):
            issue("A reviewer must verify model-detected damage against the declared damage type.", claim, photo)
    if failed:
        issue("One or more attachments are missing, unreadable or did not yield claim fields.", *failed)
    if chosen and chosen["confidence"] < .65:
        issue("The repair estimate extraction needs manual verification.", chosen)
    if facts["declared_date"] and day and facts["declared_date"] < day:
        issue("The claim was declared before the incident date.", claim, weight=.55, category="timing")
    declared = facts["amount_eur"]
    if collision and chosen:
        estimate = chosen["attributes"]["amount_eur"]
        if declared is not None and abs(declared - estimate) >= max(500, .25 * max(declared, estimate)):
            issue("The declared repair amount materially differs from the written estimate.", claim, chosen,
                  weight=.40 if chosen["confidence"] >= .80 else 0, category="amount")
        for other in estimates:
            other_total = other["attributes"]["amount_eur"]
            if other is not chosen and abs(other_total - estimate) >= max(500, .25 * max(other_total, estimate)):
                issue("Submitted repair estimates contain materially different totals.", chosen, other,
                      weight=.35 if min(chosen["confidence"], other["confidence"]) >= .80 else 0, category="amount")
    for item in docs:
        fields = item["attributes"]
        reliable = item["confidence"] >= .80
        if fields.get("conflicting_amounts_eur"):
            issue("A document contains competing repair totals. Verify the payable amount.", item)
        if collision and day and fields.get("estimate_date") and fields["estimate_date"] < day:
            issue("The repair estimate predates the reported incident.", claim, item,
                  weight=.35 if reliable else 0, category="timing")
        if day and fields.get("incident_date") and fields["incident_date"] != day:
            issue("A supporting document gives a different incident date.", claim, item,
                  weight=.45 if reliable else 0, category="timing")
        if facts["vehicle"] and fields.get("vehicle"):
            normalize_vehicle = lambda value: re.sub(r"[^\w]", "", value.casefold())
            if normalize_vehicle(facts["vehicle"]) != normalize_vehicle(fields["vehicle"]):
                issue("The form and a supporting document identify different vehicles.", claim, item,
                      weight=.35 if reliable else 0, category="identity")
    same_view = [item for item in photos if facts["view"] and item["attributes"]["view"] == facts["view"]]
    if collision and same_view and all(item["attributes"]["visible_damage"] is False for item in same_view):
        issue("Illustration metadata for the declared view describes no visible damage.", claim, *same_view,
              weight=.25 if chosen else 0, category="visual")
    if collision and facts["damage_type"]:
        model_photos = [item for item in photos if any(detection["confidence"] >= .65
                        for detection in item["attributes"]["detections"])]
        if model_photos and all(detection["type"] != facts["damage_type"] for item in model_photos
                                for detection in item["attributes"]["detections"]):
            issue("High-confidence photo detections differ from the declared damage type. Verify the photos.",
                  claim, *model_photos, weight=.15, category="visual")
    for repeated in duplicates:
        issue("Two attachments contain exactly the same bytes.", *repeated, weight=.15, category="duplicate")

    # Correlated signals share one contribution per category.
    category_weights = {}
    for factor in sorted(factors, key=lambda item: -item["weight"]):
        category = factor["category"]
        factor["contribution"] = 0 if category in category_weights else factor["weight"]
        category_weights.setdefault(category, factor["weight"])
    score = round(min(.99, .08 + sum(category_weights.values())), 2)
    high = score >= arbiter.FRAUD_REVIEW_THRESHOLD
    can_approve = bool(collision and active_collision and chosen and photo and not issues)
    excluded = bool(facts["incident_type"] == "mechanical_failure" and active and not issues)
    risk = "high" if high else "elevated" if factors else "unknown" if issues else "low"
    audit = evidence("audit", "form", "Consistency review of structured claim evidence.", "audit#consistency",
                     kind="audit", collision=collision, active_collision=active_collision, can_approve=can_approve,
                     excluded_mechanical=excluded, estimate_id=chosen["evidence_id"] if chosen else None,
                     photo_id=photo["evidence_id"] if photo else None, risk_level=risk,
                     factors=factors, support=list(dict.fromkeys(support)))
    return audit, {"score": score, "signals": list(dict.fromkeys(factor["reason"] for factor in factors))}, {
        "status": "inconsistent" if factors else "ambiguous" if issues else "consistent", "issues": issues,
    }


def process_claim(payload, attachments=()):
    started = perf_counter()
    timings = {}
    facts = claim_facts(payload)
    claim = evidence("claim", "form", "Facts reported in the claim form.", "claim.json#/incident", kind="claim", **facts)
    items, seen, duplicates = [claim], {}, []
    timings["ingestion"] = (perf_counter() - started) * 1000
    if len(attachments) > MAX_ATTACHMENTS:
        items.append(evidence("attachment-limit", "form", "Only the first 12 attachments were processed.",
                              "claim.json#/attachments", 0, error="invalid_input"))
    for position, attachment in enumerate(attachments[:MAX_ATTACHMENTS], 1):
        name, content, kind, _ = attachment
        stage = "vision" if kind == "photo" else "documents"
        step = perf_counter()
        digest = hashlib.sha256(content).digest() if content and len(content) <= MAX_FILE_BYTES else None
        original = seen.get(digest)
        if original:
            source = "image" if kind == "photo" else "pdf"
            primary = f"attachment-{position}" + ("-1" if source == "pdf" else "")
            duplicate = evidence(primary, source, "Duplicate bytes. The first copy supplies the analysis.",
                                 Path(name).name, kind="duplicate", support=[original["evidence_id"]])
            items.append(duplicate)
            duplicates.append((original, duplicate))
        else:
            try:
                extracted = attachment_evidence(position, attachment)
            except Exception as err:
                # An agent failure is recorded and the remaining agents still run.
                extracted = [evidence(f"attachment-{position}", "image" if kind == "photo" else "pdf",
                                      "Attachment analysis failed.", Path(name).name, 0,
                                      error="low_quality" if isinstance(err, (OSError, ValueError)) else "extraction_failed",
                                      failure_type=type(err).__name__)]
            items.extend(extracted)
            if digest is not None:
                seen[digest] = extracted[0]
        timings[stage] = timings.get(stage, 0) + (perf_counter() - step) * 1000

    step = perf_counter()
    policy_data = contract.policies().get(facts["policy_id"])
    policy = (evidence("policy", "contract", "Verified policy record from the organizer catalog.",
                       f"policies.json#{facts['policy_id']}", kind="policy", **policy_data) if policy_data else None)
    if policy:
        items.append(policy)
    query = facts["description"] or "missing evidence"
    retrieval = contract.retrieve(query)
    # The case-specific retrieval is complemented by the decision checklist.
    clause_ids = list(dict.fromkeys([*(row[0] for row in retrieval), *decision_clause_ids()]))
    items.extend(contract.clause_evidence(clause_id) for clause_id in clause_ids)
    timings["retrieval"] = (perf_counter() - step) * 1000
    step = perf_counter()
    audit, fraud, consistency = audit_evidence(items, claim, policy, duplicates)
    store = {"claim_id": facts["claim_id"], "domain": "auto", "evidences": items + [audit],
             "fraud": fraud, "consistency": consistency}
    timings["fraud_and_audit"] = (perf_counter() - step) * 1000
    step = perf_counter()
    errors = [item["attributes"]["error"] for item in items if "error" in item["attributes"]]
    if not facts["input_valid"]:
        errors.append("invalid_input")
    try:
        validate_store(store)
        contract.validate_excerpts(items)
        decision = arbiter.decide(store)
        validate_decision(decision, store)
    except (ValueError, KeyError, ValidationError) as err:
        return {"evidence_store": store, "decision": None, "errors": errors + ["citation_invalid"],
                "rejected_output": str(err), "review_status": "pending", "timings_ms": timings}
    timings["decision"] = (perf_counter() - step) * 1000
    timings["total"] = (perf_counter() - started) * 1000
    return {"evidence_store": store, "decision": decision, "letter": arbiter.response_letter(decision),
            "errors": errors, "review_status": "pending" if decision["needs_human_review"] else "not_required",
            "timings_ms": timings, "retrieval": [{"clause_id": row[0], "score": row[1]} for row in retrieval]}
