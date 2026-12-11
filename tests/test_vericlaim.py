import copy
import io
from pathlib import Path

import pymupdf
import pytest
from PIL import Image, ImageDraw, ImageFont

from vericlaim import arbiter, contract, documents, pipeline, vision
from vericlaim.evidence import ROOT, validate_decision
from vericlaim.preprocessing import read_json


def sample(number="001"):
    payload, folder = pipeline.samples()[f"CLM-SYN-{number}"]
    return payload, pipeline.sample_files(payload, folder)


@pytest.mark.parametrize("expected", read_json(ROOT / "data/synthetic-dataset/expected-results.json"))
def test_official_cases(expected):
    claim, attachments = sample(expected["claim_id"][-3:])
    report = pipeline.process_claim(claim, attachments)
    decision = report["decision"]
    assert decision["decision"] == expected["coverage_decision"]
    assert decision["route"] == expected["route"]
    assert decision["fraud_risk"] == expected["fraud_risk"]
    assert set(expected["required_citations"]) <= set(decision["clause_ids"])
    validate_decision(decision, report["evidence_store"])
    if decision["decision"] == "covered":
        assert decision["eligible_amount_eur"] == 1550


def test_demo_does_not_infer_missing_policy_terms():
    claim, folder = pipeline.samples()["CLM-DEMO-001"]
    report = pipeline.process_claim(claim, pipeline.sample_files(claim, folder))
    assert report["decision"]["route"] == "human_review"
    assert "No verified policy" in report["decision"]["explanation"]
    assert any(item["attributes"].get("amount_eur") == 1850 for item in report["evidence_store"]["evidences"])


def test_missing_estimate_changes_the_previously_covered_claim():
    claim, attachments = sample()
    report = pipeline.process_claim(claim, attachments[:1])
    assert report["decision"]["route"] == "human_review"
    assert report["decision"]["fraud_risk"] == "unknown"
    assert not report["decision"]["fraud_signals"]


def test_changed_incident_date_changes_same_claim():
    claim, attachments = sample()
    changed = copy.deepcopy(claim)
    changed["incident"]["date"] = "2026-12-01"
    changed["estimated_amount_eur"] = 8000
    report = pipeline.process_claim(changed, attachments)
    assert report["decision"]["route"] == "fraud_review"
    assert len(report["decision"]["fraud_signals"]) == 2


def test_corrupt_photo_is_observable():
    claim, attachments = sample()
    report = pipeline.process_claim(claim, [("bad.jpg", b"bad", "photo", False), attachments[1]])
    assert "low_quality" in report["errors"]
    assert report["decision"]["route"] == "human_review"


def test_corrupt_pdf_is_observable():
    claim, attachments = sample()
    report = pipeline.process_claim(claim, [attachments[0], ("bad.pdf", b"bad", "document", False)])
    assert report["errors"]
    assert report["decision"]["route"] == "human_review"


def test_agent_failure_still_runs_document_agent(monkeypatch):
    claim, attachments = sample()
    def failure(*_):
        raise RuntimeError("Model unavailable")
    monkeypatch.setattr(vision, "analyze_image", failure)
    report = pipeline.process_claim(claim, attachments)
    assert report["errors"] == ["extraction_failed"]
    assert report["decision"]["route"] == "human_review"
    assert any(item["attributes"].get("kind") == "document" for item in report["evidence_store"]["evidences"])


def test_duplicate_bytes_are_cited():
    claim, attachments = sample()
    name, content, kind, trusted = attachments[1]
    report = pipeline.process_claim(claim, [*attachments, (f"second-{name}", content, kind, trusted)])
    assert report["decision"]["needs_human_review"]
    assert "Two attachments contain exactly the same bytes." in report["decision"]["fraud_signals"]
    assert {"ev-attachment-2-1", "ev-attachment-3-1"} <= set(report["decision"]["citations"])


def test_blind_arbiter(monkeypatch):
    claim, attachments = sample()
    store = pipeline.process_claim(claim, attachments)["evidence_store"]
    def forbidden(*_args, **_kwargs):
        pytest.fail("Blind arbiter accessed a file")
    monkeypatch.setattr(Path, "open", forbidden)
    assert arbiter.decide(store)["eligible_amount_eur"] == 1550


def test_invented_citation_rejected_and_reported(monkeypatch):
    claim, attachments = sample()
    original = arbiter.decide
    def altered(store):
        result = original(store)
        result["citations"].append("ev-fabricated")
        return result
    monkeypatch.setattr(arbiter, "decide", altered)
    report = pipeline.process_claim(claim, attachments)
    assert report["decision"] is None
    assert report["errors"] == ["citation_invalid"]
    assert "ev-fabricated" in report["rejected_output"]


def test_unsupported_compensation_rejected():
    claim, attachments = sample()
    report = pipeline.process_claim(claim, attachments)
    decision = dict(report["decision"], eligible_amount_eur=1700)
    with pytest.raises(ValueError, match="Compensation"):
        validate_decision(decision, report["evidence_store"])


def test_unsupported_clause_excerpt_rejected(monkeypatch):
    claim, attachments = sample()
    original = contract.clause_evidence
    monkeypatch.setattr(contract, "clause_evidence", lambda key: dict(original(key), claim="Unsupported excerpt"))
    report = pipeline.process_claim(claim, attachments)
    assert report["decision"] is None
    assert "does not match the source" in report["rejected_output"]


def test_invalid_claim_routes_safely():
    report = pipeline.process_claim({"domain": "home", "incident": "invalid"})
    assert report["decision"]["decision"] == "undetermined"
    assert "invalid_input" in report["errors"]


def test_pdf_text_extraction():
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((70, 90), "Repair amount: 1,850 EUR\nEstimate date: 2026-11-18")
        content = pdf.tobytes()
    [(page, text, confidence)] = documents.document_pages("estimate.pdf", content)
    assert page == 1 and confidence == 1
    assert documents.extract_fields(text) == {"amount_eur": 1850, "estimate_date": "2026-11-18"}
    assert "amount_eur" not in documents.extract_fields("Total: 500 USD")


def test_generated_image_supports_ocr():
    image = Image.new("RGB", (930, 280), "white")
    font = ImageFont.load_default(size=36)
    ImageDraw.Draw(image).text((32, 60), "Repair amount: 1850 EUR\nEstimate date: 2026-11-18",
                               fill="black", font=font, spacing=15)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    try:
        [(page, text, confidence)] = documents.document_pages("invoice.png", buffer.getvalue())
    except RuntimeError as error:
        if "Tesseract is unavailable" in str(error):
            pytest.skip(str(error))
        raise
    assert page == 1 and confidence > .6
    assert documents.extract_fields(text)["amount_eur"] == 1850
    with pymupdf.open() as pdf:
        pdf_page = pdf.new_page(width=620, height=186)
        pdf_page.insert_image(pdf_page.rect, stream=buffer.getvalue())
        scanned_pdf = pdf.tobytes()
    [(page, text, confidence)] = documents.document_pages("estimate.pdf", scanned_pdf)
    assert page == 1 and confidence > .6
    assert documents.extract_fields(text)["amount_eur"] == 1850


def test_streamlit_approval_and_human_review():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    app.button[0].click().run()
    assert not app.exception
    assert app.metric[0].value == "Covered"
    app.selectbox[0].set_value("CLM-SYN-002").run()
    app.button[0].click().run()
    assert not app.exception
    assert app.metric[0].value == "Undetermined"
    next(select for select in app.selectbox if select.label == "Review action").set_value("reviewed")
    app.text_area[0].set_value("Estimate requested")
    next(button for button in app.button if button.label == "Save review note").click().run()
    assert app.session_state.queue["CLM-SYN-002"] == {"status": "reviewed", "note": "Estimate requested"}


def test_local_vision_checkpoint_returns_structured_damage(monkeypatch):
    checkpoint = vision.default_checkpoint()
    image = ROOT / "data/vehide/validation/validation/01022020_104510image892040.jpg"
    if not checkpoint.is_file() or not image.is_file():
        pytest.skip("Local VehiDE checkpoint and validation image are required")
    monkeypatch.setenv("VERICLAIM_VISION_MODEL", str(checkpoint))
    _, confidence, attributes = vision.analyze_image(image.name, image.read_bytes())
    assert attributes["method"] == "yolo_vehide"
    assert 0 <= confidence <= 1
    for damage in attributes["detections"]:
        assert damage["type"] in vision.LABELS.values()
        assert len(damage["bbox_normalized"]) == 4
        assert all(0 <= value <= 1 for value in damage["bbox_normalized"])


def test_rekeyed_approval_and_uncertain_cause():
    claim, attachments = sample()
    renamed = dict(claim, claim_id="UNSEEN-REKEY-01")
    assert pipeline.process_claim(renamed, attachments)["decision"]["eligible_amount_eur"] == 1550
    uncertain = copy.deepcopy(renamed)
    uncertain["incident"]["type"] = "mechanical_failure"
    assert pipeline.process_claim(uncertain, attachments)["decision"]["route"] == "human_review"


def test_correlated_financial_flags_count_once():
    claim, attachments = sample()
    claim = dict(claim, claim_id="UNSEEN-MULTI-QUOTE", estimated_amount_eur=6100)
    alternate = ("alternate.txt", b"Grand Total: 4600 EUR\nEstimate date: 2026-11-18", "document", False)
    report = pipeline.process_claim(claim, [*attachments, alternate])
    assert report["decision"]["route"] == "human_review"
    assert report["decision"]["fraud_score"] == .48
    audit = next(item for item in report["evidence_store"]["evidences"] if item["evidence_id"] == "ev-audit")
    assert sorted(factor["contribution"] for factor in audit["attributes"]["factors"]) == [0, .4]


def test_amount_parser_flags_competing_totals():
    fields = documents.extract_fields("Grand Total: 2250 EUR\nTotal TTC: 3150 EUR")
    assert fields == {"conflicting_amounts_eur": [2250.0, 3150.0]}
    assert "amount_eur" not in documents.extract_fields("Total -500 EUR\nTotal: 600 usd")


def test_streamlit_upload_clears_stale_report_and_assesses_json():
    import json
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    app.button[0].click().run()
    assert app.metric[0].value == "Covered"
    app.radio[0].set_value("Upload claim").run()
    app.file_uploader[0].upload("invalid.json", b"[]", "application/json")
    app.button[0].click().run()
    assert app.error and not app.metric
    payload, _ = sample()
    app.file_uploader[0].upload("new.json", json.dumps(dict(payload, claim_id="UNSEEN-UPLOAD")).encode(),
                               "application/json")
    app.file_uploader[2].upload("estimate.txt", b"Grand Total: 1850 EUR", "text/plain")
    app.button[0].click().run()
    assert not app.exception
    assert app.metric[0].value == "Undetermined"
    assert app.session_state.report["decision"]["claim_id"] == "UNSEEN-UPLOAD"


def test_reassessment_preserves_reviewer_note():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    app.selectbox[0].set_value("CLM-SYN-002").run()
    app.button[0].click().run()
    app.text_area[0].set_value("Asked for a new scan")
    next(button for button in app.button if button.label == "Save review note").click().run()
    app.button[0].click().run()
    assert app.session_state.queue["CLM-SYN-002"]["note"] == "Asked for a new scan"


def test_real_photo_scanned_pdf_review_and_downloads(monkeypatch):
    import json
    import os
    import shutil

    from streamlit.runtime.memory_media_file_storage import MemoryMediaFileStorage
    from streamlit.testing.v1 import AppTest
    from vericlaim.final_claim_evaluation import SCENARIOS, case_input

    if not vision.default_checkpoint().is_file():
        pytest.skip("The local damage checkpoint is required for actual photo inference")
    if not any((ROOT / "data/cardd/CarDD_COCO/val2017").glob("*.jpg")):
        pytest.skip("The local CarDD validation set is required for the photo integration test")
    if not (os.getenv("TESSERACT_CMD") or shutil.which("tesseract")
            or Path("C:/Program Files/Tesseract-OCR/tesseract.exe").is_file()):
        pytest.skip("Tesseract is required for the scanned PDF integration test")
    case = next(item for item in read_json(SCENARIOS) if item["id"] == "FIELD-02")
    payload, attachments = case_input(case)
    captured = {}
    load_media = MemoryMediaFileStorage.load_and_get_id

    def inspect_download(storage, data, mimetype, kind, filename=None):
        file_id = load_media(storage, data, mimetype, kind, filename)
        if filename in {"FIELD-02-report.json", "FIELD-02-letter.txt"}:
            captured[filename] = storage.get_file(file_id).content
        return file_id

    monkeypatch.setattr(MemoryMediaFileStorage, "load_and_get_id", inspect_download)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    app.radio[0].set_value("Upload claim").run()
    app.file_uploader[0].upload("claim.json", json.dumps(payload).encode(), "application/json")
    app.file_uploader[1].upload(attachments[0][0], attachments[0][1], "image/jpeg")
    app.file_uploader[2].upload(attachments[1][0], attachments[1][1], "application/pdf")
    app.button[0].click().run()
    assert not app.exception
    report = json.loads(captured["FIELD-02-report.json"])
    assert report["decision"]["route"] == "fraud_review"
    assert any(item["attributes"].get("method") == "yolo_vehide" for item in report["evidence_store"]["evidences"])
    assert any(item["attributes"].get("amount_eur") == 980 and item["source_ref"].endswith("#page=1")
               for item in report["evidence_store"]["evidences"] if item["source_type"] == "pdf")
    validate_decision(report["decision"], report["evidence_store"])
    assert b"FIELD-02" in captured["FIELD-02-letter.txt"] and b"C-04" in captured["FIELD-02-letter.txt"]
    app.text_area[0].set_value("Verify the repair dates with the garage.")
    next(button for button in app.button if button.label == "Save review note").click().run()
    assert json.loads(captured["FIELD-02-report.json"])["reviewer_record"]["note"] == (
        "Verify the repair dates with the garage."
    )


def test_assessment_has_no_access_to_expected_outcome_files(monkeypatch):
    claim, attachments = sample()
    original_open = Path.open

    def protected_open(path, *args, **kwargs):
        assert path.name not in {"expected-results.json", "final_claim_scenarios.json"}
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", protected_open)
    result = pipeline.process_claim(dict(claim, claim_id="FIELD-UNPUBLISHED"), attachments)
    assert result["decision"]["eligible_amount_eur"] == 1550
