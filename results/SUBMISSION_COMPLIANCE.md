# VeriClaim submission compliance

[Submission checklist](../SUBMISSION.md) · [Measured outputs](submission-metrics.json) · [Final evaluation](FINAL_DELIVERY.md) · [Deck](../latex/presentation.pdf)

## Mandatory evaluation

The four organizer fixtures ran through the published pipeline. Independently drafted intake scenarios pair locally held CarDD validation photos with generated scanned estimates. CarDD test remains reserved for the separate locked vision benchmark. Expected routes and decisions are read by the evaluator. The pipeline receives the claim and attachments. Fraud metrics measure the **fraud-review route** against scenario labels.

| Metric | Organizer fixtures | Independent scenarios |
| --- | ---: | ---: |
| Correct coverage decisions | 4/4 | 11/11 |
| Exact routing | 4/4 | 10/11 |
| Automatic route precision | 2/2 | 1/1 |
| Any review precision / recall, including fraud review | 2/2 / 2/2 | 10/10 / 10/10 |
| Exact `human_review` route precision | 1/1 | 6/6 |
| Review or abstention rate | 2/4 (50.0%) | 10/11 (90.9%) |
| Decisions without a valid citation | 0/4 | 0/11 |
| Citation occurrences resolving in the EvidenceStore | 22/22 | 63/63 |
| Citation sets that support the decision and route, manual case check | 4/4 | 10/11 |
| Fraud-review TP / FP / TN / FN | 1 / 0 / 3 / 0 | 3 / 1 / 7 / 0 |
| Fraud-review precision / recall / F1 | 1.000 / 1.000 / 1.000 | 0.750 / 1.000 / 0.857 |
| Warm mean / p95 | 3.7 / 4.3 ms | 418 / 704 ms |

| Official claim | Actual decision and route | Evidence |
| --- | --- | --- |
| CLM-SYN-001 | `covered`, `automatic`, score 0.08, EUR 1,550 eligible | C-01 collision cover and C-05 EUR 300 deductible |
| CLM-SYN-002 | `undetermined`, `human_review`, score 0.08 | C-03 and the audit identify the missing estimate |
| CLM-SYN-003 | `undetermined`, `fraud_review`, score 0.83 | C-04, the estimate and audit record the timing and amount conflicts |
| CLM-SYN-004 | `not_covered`, `automatic`, score 0.08 | C-02 excludes internal mechanical failure |

**Citation support.** For each case, the audit compared the cited form, contract clause, attachments where available and consistency findings with the reason for the actual outcome. Coverage and exclusions agree with the four official clause requirements. In the independent cases, C-03 and the consistency findings support the six ordinary review routes. C-02 and the recorded cause support the automatic exclusion. The amount, timing or vehicle discrepancies support fraud review in FIELD-02, FIELD-07 and FIELD-09. FIELD-10 cites a real portal timestamp and C-04, but the timestamp is close to midnight and the incident lacks a timezone. That evidence supports verification and is insufficient for the stronger escalation. The metric uses whole citation sets because several citations jointly support a conclusion. Structural validity is separately counted per citation occurrence.

**Fraud threshold and scores.** The fraud-review threshold is 0.60. Across the 15 cases, scores were 0.08 (eight), 0.23 (one), 0.43 (one), 0.63 (one) and 0.83 (four). FIELD-10 is the observed false positive. No false negatives were observed among the four cases labeled for fraud review. These small samples do not establish a production error rate or score calibration. A flag records suspicion for review.

**Extraction.** Exact match was 5/5 fields on the text proof and 50/50 fields on 10 distinct generated scan instances, checking total, estimate date, vehicle, zone and reference. These scans share a template. FUNSD supplies the heterogeneous published benchmark and the [OCR comparison](ocr-comparison.json) records its token metrics. The [optimization report](OPTIMIZATION.md) also records retrieval and cold inference results.

**Agent outcomes.** During the 15 normal cases, vision reported 0 attachment errors in 13 requests and document extraction reported 0 in 14 (including one duplicate handled without re-extraction). Ingestion, contract, fraud/audit and arbitration completed without an unhandled error on all 15 cases. Missing or uninformative evidence can still require review. The suite rejected one injected schema violation and one injected citation violation. Both left review pending and emitted zero regenerated outputs. The pipeline reports both failures under its shared `citation_invalid` code.

| Controlled perturbation | Result |
| --- | --- |
| Missing image or missing estimate | `human_review`, audit records the missing support |
| Corrupt image or corrupt estimate | `human_review`, attachment error retained |
| Missing checkpoint on a raster input | `human_review`, model error retained |
| Invalid decision schema or unknown citation ID | Decision withheld and review pending |

Reproduce with `py -3.12 -m vericlaim.submission_check` using the local CarDD validation images, deployed weights and Tesseract. The organizer tests can be run without research assets using `py -3.12 -m pytest -q tests` after installing the ML requirements.

## Operating cost per claim

Local inference has no external API charge. At a measured 0.418-second warm mean, an **assumed** incremental draw of 120 W and electricity at **EUR 0.25/kWh**, compute electricity is about **EUR 0.0000035 per warm claim** (`0.12 kW × 0.418 s ÷ 3,600 × EUR 0.25/kWh`). The 9.41-second cold median from the earlier [multimodal workflow benchmark](OPTIMIZATION.md) would use about EUR 0.000078 at the same assumed draw. Neither draw nor electricity price was measured. Hosting, hardware, idle power, storage, networking and taxes are excluded.

For a staffing scenario, two minutes per referral at EUR 24/hour costs **EUR 0.80 per reviewed claim**. At an assumed 25% referral rate, incremental electricity plus review time is about **EUR 0.20 per claim**. Using the organizer fixtures' 50% referral rate solely as a sensitivity case gives about EUR 0.40. The true referral rate and handling time would need a deployment sample.

## Dataset provenance and licensing

| Dataset | Role | Terms and evidence |
| --- | --- | --- |
| VehiDE | Training and validation | Apache 2.0 is documented by the organizers and corroborated by a dataset index. The primary Kaggle license field for the downloaded archive was unavailable during this check. Verify it before relying on the grant for further reuse. [Organizer catalog](../DATASETS.md#images-de-dommages-automobiles) · [Kaggle listing](https://www.kaggle.com/datasets/hendrichscullen/vehide-dataset-automatic-vehicle-damage-detection) · [Indexed license](https://free2aitools.com/dataset/hendrichscullen/vehide-dataset-automatic-vehicle-damage-detection) |
| CarDD | Local validation photos and separate held-out benchmark | PIC Lab requires prior consent even for scientific research and prior authorization for commercial use or redistribution. The public repo contains aggregate scores. No permission record was available for this check, so clearance of the benchmark remains open. [License form](https://cardd-ustc.github.io/docs/CarDD_license.pdf) · [Wang, Li and Wu, IEEE T-ITS (2023)](https://doi.org/10.1109/TITS.2023.3258480) |
| FUNSD | Local OCR benchmark | EPFL restricts use to noncommercial research and education. The original RVL-CDIP scans may require separate clearances. [Official terms](https://guillaumejaume.github.io/FUNSD/work/) |
| Fraud Oracle | Local tabular experiment | The organizer records the matching Kaggle listing as CC0. The exact downloaded version's terms could not be independently reverified. [Organizer catalog](../DATASETS.md#fraude-et-dossiers-dassurance) · [Kaggle listing](https://www.kaggle.com/datasets/shivamb/vehicle-claim-fraud-detection) |
| Claims 2021 | Local tabular experiment | The matching 17,998-row source lists unspecified terms in the organizer notes. The original archive's redistribution grant could not be confirmed. [Organizer catalog](../DATASETS.md#fraude-et-dossiers-dassurance) · [Candidate Kaggle listing](https://www.kaggle.com/datasets/surekharamireddy/fraudulent-claim-on-cars-physical-damage) |
| Organizer demo and synthetic fixtures | Public demo, coverage and routing tests | Supplied with the challenge in the central repository. [Dataset notes](../data/synthetic-dataset/README.md) |

The public detector was fine-tuned on VehiDE. The CarDD run is a transfer benchmark. The GitHub and Hugging Face artifacts contain aggregate results, the team's synthetic examples and the organizers' supplied fixtures. The two experimental fraud models stay local. The [model card](../release/MODEL_CARD.md) declares AGPL-3.0 for the Ultralytics-derived checkpoint and describes its upstream dependencies.

## Repository history

The pre-compliance audit covered the five reachable commits in the fork's `main` and `team-vericlaim` refs through `fc55faa`, including 113 unique stored blobs. It searched text and Office XML for common credential formats and reviewed tracked data paths, notebook artifacts and presentations for raw dataset content. It found no credential candidates, customer case files, raw dataset archives, model binaries or prohibited research-data assets. Public fixture files and credited contributor names are intentional. Pattern-based scanning does not rule out every possible secret or identifier. [.gitignore](../.gitignore) · [Organizer data rules](../DATASETS.md#interdictions)

## Clean clone and publication

- Cloned the public team branch into a new environment with Python 3.12.10. Base dependencies installed and all four official cases plus the demo passed decision validation. Streamlit returned HTTP 200 and its health endpoint passed. The full ML requirements installed, `pip check` passed, and **25 tests passed with two local-data tests skipped**. A downloaded checkpoint ran inference on a generated blank image and returned zero detections. The full workspace passed **27/27 tests**, including the two research-asset integration tests.
- The [public GitHub fork](https://github.com/carteeeltheboss/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge/tree/team-vericlaim) and the [public model repository](https://huggingface.co/carteeeltheboss/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge) resolve. Both the PyTorch and TorchScript downloads matched the published [SHA-256 manifest](https://huggingface.co/carteeeltheboss/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge/resolve/main/SHA256SUMS.txt).
- [COLLABORATION.md](../COLLABORATION.md) requires central `Write` access for a direct team branch. GitHub reports `READ` for the signed-in account, no pending invitation, no central `team-vericlaim` branch and no existing PR for that branch. The public fork branch descends from central `main`. The [cross-fork comparison](https://github.com/BendaoudHamza/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge/compare/main...carteeeltheboss:team-vericlaim?expand=1) and [PR text](../SUBMISSION.md#equipe-et-branche) are ready if the organizer accepts that path. The central submission remains pending.

## Evaluation rubric evidence

| [EVALUATION.md criterion](../EVALUATION.md) | Points available | Evidence |
| --- | ---: | --- |
| Working, complete prototype | 25 | [Launch and sample walkthrough](../README.md#run-vericlaim-locally), [app integration tests](../tests/test_vericlaim.py) |
| Multimodal approach | 20 | [Architecture and boundaries](../ARCHITECTURE.md#local-implementation), [final vision and intake tests](FINAL_DELIVERY.md) |
| Fraud and decision quality | 15 | [Risk and routing metrics](#mandatory-evaluation), [risk logic](../vericlaim/pipeline.py#L119) |
| Evaluation rigor | 15 | [Raw measurements](submission-metrics.json), [reproduction script](../vericlaim/submission_check.py), [holdout protocol](FINAL_DELIVERY.md) |
| Traceability and explainability | 10 | [EvidenceStore schema](../contracts/evidence-store.schema.json), [validator](../vericlaim/evidence.py), [decision example](example-decision.json) |
| Code and documentation | 10 | [README](../README.md), [source](../vericlaim/), [tests](../tests/) |
| Presentation and demonstration | 5 | [Compiled deck](../latex/presentation.pdf), [seven-minute run of show](../latex/RUN_OF_SHOW.md) |
