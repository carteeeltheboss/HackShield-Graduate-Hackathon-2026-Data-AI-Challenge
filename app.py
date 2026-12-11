"""Streamlit entry point for the local VeriClaim prototype."""

import io
import json
from hashlib import sha256
from pathlib import Path

import streamlit as st
from PIL import ImageDraw

from vericlaim import contract, documents, pipeline

st.set_page_config(page_title="VeriClaim", page_icon="🚘", layout="wide")
st.title("VeriClaim")
st.caption("Auto claim assessment and evidence review")

if "queue" not in st.session_state:
    st.session_state.queue = {}
if "review_inputs" not in st.session_state:
    st.session_state.review_inputs = {}

sample_cases = pipeline.samples()
with st.sidebar:
    mode = st.radio("Claim source", ["Organizer sample", "Upload claim"])
    if mode == "Organizer sample":
        sample = st.selectbox("Sample claim", list(sample_cases), index=1)
    else:
        uploaded_form = st.file_uploader("Claim JSON", type=["json"])
        photo_files = st.file_uploader("Vehicle photos", type=["png", "jpg", "jpeg", "webp"], accept_multiple_files=True)
        document_files = st.file_uploader("Repair estimate and supporting documents",
                                          type=["pdf", "txt", "png", "jpg", "jpeg"], accept_multiple_files=True)
        st.caption("Up to 12 attachments, 12 MB each. Use a policy ID from the organizer catalog.")
        st.caption("The first vehicle photo loads the local vision model.")
        with st.expander("Policy IDs"):
            st.write(", ".join(contract.policies()))
    run = st.button("Assess claim", type="primary")

if run:
    if mode == "Organizer sample":
        payload, folder = sample_cases[sample]
        attachments = pipeline.sample_files(payload, folder)
    else:
        try:
            if not uploaded_form or uploaded_form.size > 128 * 1024:
                raise ValueError("Upload a claim JSON file under 128 KB.")
            payload = json.loads(uploaded_form.getvalue())
            if not isinstance(payload, dict):
                raise ValueError("The claim JSON must contain one object.")
        except (ValueError, UnicodeDecodeError) as error:
            st.session_state.pop("report", None)
            st.session_state.pop("attachments", None)
            st.error(f"Claim form rejected: {error}")
            st.stop()
        attachments = [(file.name, file.getvalue(), kind, False)
                       for kind, files in [("photo", photo_files), ("document", document_files)]
                       for file in files[:pipeline.MAX_ATTACHMENTS + 1]]
    with st.spinner("Checking claim evidence"):
        report = pipeline.process_claim(payload, attachments)
    st.session_state.report = report
    st.session_state.attachments = attachments
    key = report["evidence_store"]["claim_id"]
    signature = sha256(json.dumps(payload, sort_keys=True).encode("utf-8"))
    for name, content, kind, trusted in attachments:
        signature.update(json.dumps([name, kind, trusted]).encode("utf-8"))
        signature.update(sha256(content or b"").digest())
    fingerprint = signature.hexdigest()
    if st.session_state.review_inputs.get(key) != fingerprint:
        st.session_state.queue.pop(key, None)
        st.session_state.review_inputs[key] = fingerprint
    if report["review_status"] == "pending":
        entry = st.session_state.queue.setdefault(key, {"status": "pending", "note": ""})
        entry["status"] = "pending"  # Reassessment opens the review again and keeps the previous note.

report = st.session_state.get("report")
if report:
    store = report["evidence_store"]
    claim_id = store["claim_id"]
    decision = report["decision"]
    st.subheader(claim_id)
    if mode == "Organizer sample" and sample != claim_id:
        st.caption(f"This report is for {claim_id}. Select Assess claim to run {sample}.")
    if decision:
        status, fraud, amount = st.columns(3)
        status.metric("Decision", decision["decision"].replace("_", " ").title())
        fraud.metric("Fraud risk score", f"{decision['fraud_score']:.2f}", decision["fraud_risk"], delta_color="off")
        amount.metric("Eligible compensation", "Pending" if decision["eligible_amount_eur"] is None
                      and decision["needs_human_review"] else "—" if decision["eligible_amount_eur"] is None
                      else f"€{decision['eligible_amount_eur']:,.2f}")
        st.write(decision["explanation"])
    else:
        st.error("Decision output was rejected. Human review is required.")
        st.code(report["rejected_output"])
    if report["errors"]:
        st.warning("Processing states: " + ", ".join(sorted(set(report["errors"]))))

    overview, damage, evidence_tab, review = st.tabs(["Assessment", "Damage", "Evidence", "Human review"])
    with overview:
        st.subheader("Extracted information")
        for item in store["evidences"]:
            attributes = item["attributes"]
            if attributes.get("kind") in ("claim", "document", "policy"):
                values = {key: value for key, value in attributes.items()
                          if key not in ("kind", "input_valid", "claim_id") and value is not None}
                with st.expander(f"{attributes['kind'].title()} evidence", expanded=attributes["kind"] == "document"):
                    st.text(item["source_ref"])
                    st.json(values)
        st.subheader("Contract clauses")
        cited = set(decision["clause_ids"]) if decision else set()
        retrieved = {item["clause_id"] for item in report.get("retrieval", [])}
        for item in store["evidences"]:
            attributes = item["attributes"]
            if attributes.get("clause_id") in (cited | retrieved):
                status = "cited in decision" if attributes["clause_id"] in cited else "retrieved"
                st.markdown(f"**{attributes['clause_id']} · {attributes['title']}** — {status}")
                st.write(item["claim"])
        st.subheader("Risk factors")
        audit = next(item for item in store["evidences"] if item["evidence_id"] == "ev-audit")
        if audit["attributes"]["factors"]:
            for factor in audit["attributes"]["factors"]:
                contribution = factor.get("contribution", factor["weight"])
                st.write(f"+{contribution:.2f} · {factor['reason']} ({', '.join(factor['support'])})")
        else:
            st.write("No scored contradictions.")
        for issue in store["consistency"]["issues"]:
            st.write("• " + issue)
    with damage:
        if not any(kind == "photo" and content for _, content, kind, _ in st.session_state.attachments):
            st.info("This assessment has no attached vehicle photos.")
        for position, (name, content, kind, trusted) in enumerate(st.session_state.attachments[:12], 1):
            if kind != "photo" or not content:
                continue
            item = next((item for item in store["evidences"]
                         if item["evidence_id"] == f"ev-attachment-{position}"), None)
            if not item:
                continue
            st.text(Path(name).name)
            st.write(item["claim"])
            if item["attributes"].get("error") or len(content) > pipeline.MAX_FILE_BYTES:
                st.caption("Preview unavailable.")
                continue
            if trusted and Path(name).suffix.lower() == ".svg":
                st.image(content.decode("utf-8"), width=560)
            else:
                try:
                    image = documents.clean_image(content)
                    image.thumbnail((900, 700))
                    overlay = ImageDraw.Draw(image)
                    for detection in item["attributes"].get("detections", []):
                        x1, y1, x2, y2 = detection["bbox_normalized"]
                        coords = (x1 * image.width, y1 * image.height, x2 * image.width, y2 * image.height)
                        polygon = [(x * image.width, y * image.height)
                                   for x, y in detection["polygon_normalized"]]
                        if len(polygon) >= 3:
                            overlay.polygon(polygon, outline="#43e4bd", width=2)
                        overlay.rectangle(coords, outline="#ffc44f", width=3)
                        overlay.text(coords[:2], f"{detection['type']} {detection['confidence']:.2f}", fill="#ffc44f")
                    output = io.BytesIO()
                    image.save(output, format="PNG")
                    st.image(output.getvalue(), width=560)
                except (OSError, ValueError):
                    st.caption("Preview unavailable.")
    with evidence_tab:
        st.json(store, expanded=2)
    with review:
        st.caption("Review records are kept in this browser session and included in the report download.")
        if st.session_state.queue:
            selected = st.selectbox("Review queue", list(st.session_state.queue))
            entry = st.session_state.queue[selected]
            st.write(f"Status: **{entry['status']}**")
            with st.form(f"review-{selected}"):
                states = ["pending", "in review", "reviewed"]
                review_state = st.selectbox("Review action", states, index=states.index(entry["status"]))
                note = st.text_area("Reviewer note", value=entry["note"], max_chars=1000)
                if st.form_submit_button("Save review note"):
                    st.session_state.queue[selected] = {"status": review_state, "note": note}
                    st.rerun()
        else:
            st.write("The review queue is empty.")
    download = dict(report, reviewer_record=st.session_state.queue.get(claim_id))
    report_col, letter_col = st.columns(2)
    report_col.download_button("Download JSON report", json.dumps(download, ensure_ascii=False, indent=2),
                               f"{claim_id}-report.json", "application/json")
    if decision:
        letter_col.download_button("Download draft letter", report["letter"], f"{claim_id}-letter.txt", "text/plain")
else:
    st.info("Choose an organizer sample or upload a claim, then select Assess claim.")
