# VeriClaim local evaluation

This report records the initial implementation. See the [optimization report](OPTIMIZATION.md) for the refined checkpoint, expanded benchmarks, and updated latency measurements.

## Decision and traceability

| Organizer case | Expected | Observed | Clauses | Result |
| --- | --- | --- | --- | --- |
| CLM-SYN-001 | Covered automatically | Covered automatically | C-01, C-05 | €1,850 repair less €300 deductible leaves €1,550 |
| CLM-SYN-002 | Human review | Human review | C-03 | Estimate missing and the illustration does not establish damage |
| CLM-SYN-003 | Fraud review | Fraud review | C-01, C-04 | Quote predates the incident and differs from the claim amount |
| CLM-SYN-004 | Excluded automatically | Excluded automatically | C-02 | Mechanical failure without an insured collision |
| CLM-DEMO-001 | Demo only | Human review | C-03 | Estimate extracted, policy identifier absent from the verified catalog |

Decisions, routes, risk bands and required clause sets matched **4/4** organizer fixtures. Two of the four went to human review. All five reports, including the demo, passed the EvidenceStore and decision citation checks. The unknown-risk case is kept separate from the two low-risk cases. The one high-risk fixture scored 0.83 against the 0.60 review threshold.

![Risk scores on the organizer fixtures](fixture-risk.png)

Expected outcomes are read only by tests and evaluation. The four published cases are a regression check. Changing the estimate or incident date on an approved claim changed its route. The full test run passed **20/20**, covering corrupt images and PDFs, missing evidence, bad citations, unsupported compensation, duplicate content, an agent failure, OCR, checkpoint inference and the Streamlit review flow.

### Warm fixture latency

Measured 25 times per claim on five local cases, with their fixture attachments already in memory. This path uses text and SVG metadata. The OCR and raster model timings below measure those components separately.

| Stage | Mean ms | p95 ms |
| --- | ---: | ---: |
| Claim ingestion | 0.028 | 0.031 |
| Fixture image inspection | 0.083 | 0.151 |
| Text document extraction | 0.038 | 0.041 |
| Policy lookup and retrieval | 0.170 | 0.179 |
| Fraud and consistency audit | 0.012 | 0.014 |
| Decision and schema validation | 1.203 | 1.308 |
| Total through validated decision | 1.513 | 1.713 |

No agent errors were observed during the 125 warm fixture runs. The evaluation process reported 139.8 MiB RSS at the end. The host had 28 logical CPUs, 31.71 GiB RAM, a GeForce RTX 4070 Laptop GPU with 8,188 MiB VRAM, and about 122 GiB free disk. Inference uses no metered model API. Electricity, hardware and human review costs depend on deployment.

## Vehicle damage

VehiDE preprocessing retained 11,589 train and 2,322 validation images. It excluded 16 unreadable files and 18 training duplicates, including all five from groups shared with validation. It linked 303 retained PNG files under their real extension. Clipping kept 1,583 regions that extended past the frame, and 12 unrepresentable regions were discarded. YOLO labels use the largest exterior when repaired components are disconnected. CarDD COCO retained 4,000 images and 8,740 annotation instances across its official splits. It was validated separately and was kept out of VehiDE model training and scoring because the labels only partially overlap.

The YOLO11n-seg run used 1,150 training images, with additional sampling coverage for uncommon labels, and 220 validation images for checkpoint selection. It ran six epochs under the timed schedule with mixed precision. The training call took 289 seconds, including framework setup and checkpoint work. The final run evaluated the full 2,322-image cleaned validation set, which includes the checkpoint selection images.

| VehiDE validation | Precision | Recall | mAP50 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: |
| Boxes | 0.291 | 0.239 | 0.190 | 0.106 |
| Masks | 0.279 | 0.222 | 0.166 | 0.080 |

For the lightweight COCO checkpoint, 5/64 images had a whole-vehicle box that overlapped a damage box at IoU ≥ 0.50. This proxy uses COCO’s vehicle classes. The fine-tuned model matched the correct damage class and box at IoU ≥ 0.50 on 15/64 images at a 0.25 confidence cutoff. Its single-image prediction calls averaged 22.2 ms, with p95 27.0 ms, after warm-up and excluding disk decode. Ultralytics reported 4.99 ms inference per image in batched validation. Per-class mask mAP50 ranged from 0.041 for dents to 0.418 for broken glass. Example matches and misses are in the [executed evaluation notebook](../notebooks/04_evaluation.ipynb).

The native checkpoint and a TorchScript export were saved and smoke-tested. The application uses a 0.45 reporting threshold and sends uncertain photos to review. Weak recall and the lack of an independent VehiDE test set limit the claims we can make about production performance. Bundled SVGs are scanned for their authored descriptions, so the fixture decision score does not measure model quality. Source registration and contact overlays are redacted in the displayed prediction examples. The model used the original image pixels, including those overlays, so further evaluation should check whether they affect predictions.

YOLO11n-seg was chosen for its small checkpoint and support for GPU instance segmentation. CarDD publishes damage-specific pretrained options, but its Model Zoo documents an older PyTorch/MMDetection runtime and a different label taxonomy. [YOLO11 model documentation](https://docs.ultralytics.com/models/yolo11) · [CarDD Model Zoo](https://github.com/CarDD-USTC/CarDD-USTC.github.io)

## Independent fraud experiments

Thresholds maximize F1 on the chronological validation set. Average precision selects the model on validation. The following values come from the later labeled test partitions. Oracle used 1994/1995/1996. Claims 2021 used May 23 and September 9, 2016 as the inclusive fit/validation cutoffs. The supplied 12,002-row unlabeled test remains separate.

| Dataset | Model | Test AP | ROC-AUC | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Oracle | Prevalence baseline | 0.052 | 0.500 | 0.000 | 0.000 | 0.000 |
| Oracle | Logistic Regression | 0.084 | 0.649 | 0.073 | 0.784 | 0.133 |
| Oracle | **Random Forest** | **0.092** | 0.670 | 0.077 | 0.676 | 0.138 |
| Oracle | XGBoost | 0.088 | 0.645 | 0.071 | 0.751 | 0.130 |
| Claims 2021 | Prevalence baseline | 0.167 | 0.500 | 0.000 | 0.000 | 0.000 |
| Claims 2021 | Logistic Regression | 0.257 | 0.642 | 0.216 | 0.667 | 0.326 |
| Claims 2021 | Random Forest | 0.246 | 0.642 | 0.239 | 0.522 | 0.328 |
| Claims 2021 | **XGBoost** | 0.255 | 0.649 | 0.242 | 0.612 | 0.346 |

Selection used validation AP, so the selected Claims 2021 model can have a lower test AP than logistic regression. Test confusion matrices for the selected models, given as TN/FP/FN/TP, are **2,146/1,724/69/144** for Oracle and **1,378/860/174/274** for Claims 2021. Oracle's strongest permutation signal was base policy, and the Claims 2021 signal was historical claim count. The [fraud notebook](../notebooks/03_fraud_modeling.ipynb) shows sensitivity examples and precision–recall plots.

The false-positive counts illustrate the cost of optimization for F1. Both pipelines serve as research experiments because live intake lacks benchmark features such as prior claim counts, vehicle attributes and driver ratings. The application score is an evidence-based review heuristic.

## Documents and contract retrieval

- The text repair-estimate fixture matched **5/5** expected structured fields. Text PDFs, scanned PDFs and image OCR were also exercised with generated test documents.
- Tesseract on **50 FUNSD test pages** matched 4,321 words. The normalized, spatial word precision/recall/F1 were **0.664/0.508/0.575**. Mean latency was 302 ms per page and p95 508 ms, with four concurrent workers. Word matching evaluates the OCR engine. Field extraction supports the tested claim labels and still needs evaluation on representative claim documents.
- On **10 hand-authored queries**, retrieval hit the expected clause **8/10 at rank one** and **10/10 within three**. Every retrieved excerpt matched its source. The misses were an engine breakdown query that ranked collision coverage first and an absent-receipt query that ranked fraud review first. A separate decision checklist retrieves evidence for coverage, exclusions, deductibles and review so the arbiter does not depend on the top result for these cases. This is a small corpus with a hand-built synonym vocabulary.

The prototype is single-session and supports the provided auto policy catalog. Further work includes measuring field extraction on real multipage scans, comparing evidence across claims, ingesting partner policies, and persisting review assignments. Binding coverage decisions require independent validation.

## Seven-minute demo

1. **0:00–0:45** Show the claim form, repair estimate and organizer illustration. Explain which inputs reach the specialists.
2. **0:45–2:00** Assess CLM-SYN-001. Show the extracted amount, C-01 and C-05, and the €1,550 result. Open the cited EvidenceStore entries.
3. **2:00–3:00** Assess CLM-SYN-002. Save a note in human review and download its JSON report.
4. **3:00–4:15** Assess CLM-SYN-003. Show why the estimate date and amount triggered review. Show CLM-SYN-004 and the exclusion citation.
5. **4:15–5:30** Open the evaluation notebook. Compare the box/mask metrics and show a matching example and a failure.
6. **5:30–6:30** Show the fraud confusion matrices and explain why the application uses evidence scoring.
7. **6:30–7:00** Show the rejected-citation test and summarize the remaining limitations.

## Artifacts and dataset use

[Pipeline metrics](pipeline-metrics.json) · [Vision metrics](vision-metrics.json) · [Oracle metrics](fraud-oracle-metrics.json) · [Claims 2021 metrics](fraud-claims2021-metrics.json) · [Example decision](example-decision.json)

VehiDE is attributed to the [Kaggle listing used in the organizer instructions](https://www.kaggle.com/datasets/hendrichscullen/vehide-dataset-automatic-vehicle-damage-detection). CarDD and FUNSD were used locally under their research terms. The fraud archives remain local with their source materials. Model weights and dataset directories are Git-ignored. Review the relevant terms before redistribution. [CarDD dataset terms](https://cardd-ustc.github.io/docs/CarDD_license.pdf) · [FUNSD terms](https://guillaumejaume.github.io/FUNSD/work/) · [Ultralytics licensing](https://www.ultralytics.com/license)
