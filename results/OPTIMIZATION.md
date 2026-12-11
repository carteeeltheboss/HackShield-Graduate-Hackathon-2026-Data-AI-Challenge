# VeriClaim optimization and validation

The refined checkpoint is deployed locally. The EvidenceStore, deterministic orchestration, blind arbiter, citation validation, and review queue retain their original boundaries.

| Measurement | Before | After |
| --- | ---: | ---: |
| VehiDE box mAP50 / mAP50–95 | 0.190 / 0.106 | 0.225 / 0.120 |
| VehiDE mask mAP50 / mAP50–95 | 0.166 / 0.080 | 0.197 / 0.095 |
| VehiDE mask precision / recall | 0.279 / 0.222 | 0.320 / 0.230 |
| FUNSD spatial word F1, 50 pages | 0.575 | 0.624 |
| Expanded retrieval, first hit / top three | 11/23 / 13/23 | 22/23 / 22/23 |
| Original retrieval, first hit / top three | 8/10 / 10/10 | 10/10 / 10/10 |
| Unseen workflow routes, prescribed scenarios | 3/4 | 4/4 |
| Warm multimodal request, mean / p95 | 338 / 370 ms | 320 / 331 ms |
| Cold multimodal request, median of three | 8.59 s | 9.41 s |

![Before and after model and OCR scores](optimization-comparison.png)

## Vision

Both checkpoints used the same 2,322 cleaned official VehiDE validation images, masks, and 416-pixel evaluation protocol. The baseline rerun reproduced the stored precision, recall, and AP. CUDA mixed precision continued from the original damage checkpoint on 1,650 class-aware sampled training images. The schedule used 512 pixels, gentler mosaic and scale, limited rotation, and patience of two evaluations. It completed nine epochs under the eight-minute training budget. The training call took 501 seconds including framework setup and checkpoint work. The same 220-image checkpoint-selection slice is included in the full validation set.

An independent audit checked normalized bounds, polygon validity and agreement with VIA annotations in a 280-image sample. All 698 converted regions in the sample were valid, and 658/658 eligible unchanged polygons matched their source geometry within rounding tolerance. Prior preprocessing retained the largest exterior of disconnected shapes. Difficult thin scratches and dents remain poor classes, at mask mAP50 **0.059** and **0.064**, respectively. Broken glass reached **0.479**. The experiment changed resolution, sample count, optimization, and augmentation together. Their individual contributions remain unmeasured.

On a separate 100-image validation slice outside checkpoint selection, class-aware box precision/recall at confidence 0.45 improved from **0.714/0.038** to **0.737/0.053** at 416 pixels. At confidence 0.30 the refined model reached **0.629/0.083**, showing the extra false positives at the lower cutoff. At 512 pixels and 0.45 the refined result was **0.720/0.068**, with p95 prediction time 55 ms versus 40 ms at 416. The app retains 416 pixels and the 0.45 display cutoff. It requires 0.70 plus a matching declared damage type for the model to support automatic approval. The earlier 64-image spot-check match count fell from 15 to 12 at its own 0.25 cutoff. The full-set AP gain does not translate into improvement on every slice or operating point.

## OCR and retrieval

The Tesseract TSV parser now treats quote characters as OCR data. This prevents a quote from absorbing later TSV rows. Spatial word recall improved from 0.508 to 0.595, while precision changed from 0.664 to 0.657. The repair parser reads grand totals, rejects negative and foreign-currency totals, and flags competing totals for review. PDF scans with a sparse text layer can still reach OCR.

On all 50 FUNSD test pages, Tesseract page segmentation mode 11 had the best word-multiset F1 of the Tesseract options (0.643, versus 0.609 for mode 3 and 0.544 for mode 6). On the same 10-page subset, mode 11 reached 0.656 F1 and 404 ms p95, mode 3 reached 0.662 and 423 ms, and RapidOCR reached 0.499 and 9.44 s. Tesseract mode 11 remains the practical default. The multiset benchmark ignores positions. The separate spatial F1 in the main table uses exact normalized text and word positions.

Retrieval keeps each numbered clause intact and combines BM25 with a small insurance concept vocabulary. Expanded questions were written and frozen separately from ranking implementation. They include three unrelated queries, which both versions rejected. The refined ranker still assigned a paraphrase about a missing photograph to the mechanical exclusion. Exact excerpts came from the source for every returned result set. Clause IDs used by decisions are validated independently from search ranking.

## Real-input workflows and fraud

The workflow benchmark pairs real VehiDE and CarDD damage photos with generated, degraded scanned PDF estimates and new claim identifiers. It checks a consistent raster claim, a date and amount contradiction, a missing estimate, and an unverified policy. The old parser missed the grand totals and sent the contradiction to ordinary review. The refined version extracted €950, cited both contradictions and routed the case to fraud review. A CarDD photo produced zero detections at the deployed threshold. Lack of a detection remains a human-review condition.

Fraud rules merge repeat evidence references and count at most the strongest contribution in each category. Exact duplicate bytes are processed once per request. Lower-confidence OCR discrepancies remain review evidence. The incompatible tabular classifiers remain independent experiments. The four organizer fixtures still match their expected routes and decisions. Runtime code reads policies and original attachments. Static source inspection located expected outcomes only in evaluation, and rekeying the approved fixture preserved its calculated amount.

Warm latency measured 12 requests per version after warm-up, alternating the two photo-plus-scanned-PDF inputs. Cold latency measured the first multimodal request in each of three fresh processes, including model initialization. It excludes fixture construction and browser/network overhead. Fresh-process wall medians including startup were 12.69 s and 13.55 s. The larger cold median and small sample prevent a cold-speed improvement claim. Scanned-document processing dominated warm latency. Its p95 moved from 331 to 287 ms in the two observed runs.

## App and verification

All **25 tests passed**. Streamlit tests verified approval, upload, corrupt JSON rejection, clearing stale results, and retaining the reviewer note when a reassessment reopens a case. The damage tab now draws mask outlines, and the assessment distinguishes cited clauses from other retrieved clauses. The local server returned a healthy response. The browser connector had no available browser session, so UI verification used Streamlit AppTest. The refined TorchScript export completed inference on a held-out photo. The saved fraud pipelines reproduced their original test metrics without refitting.

[Before workflow measurements](optimization-before.json) · [After workflow measurements](optimization-after.json) · [Baseline vision metrics](vision-baseline-metrics.json) · [Refined vision metrics](vision-refined-metrics.json) · [Threshold sensitivity](vision-operating-points.json) · [Conversion audit](vision-conversion-audit.json) · [OCR comparison](ocr-comparison.json) · [RapidOCR subset](ocr-alternatives-subset.json) · [Fixture and OCR rerun](pipeline-metrics.json)
