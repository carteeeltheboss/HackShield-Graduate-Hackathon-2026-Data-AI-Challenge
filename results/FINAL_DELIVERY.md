# VeriClaim final delivery

The deployed checkpoint was selected on VehiDE before the CarDD test was scored. The EvidenceStore schema, RAG, deterministic orchestration and blind arbiter retained their existing implementation.

| Evaluation | Refined checkpoint | Final checkpoint |
| --- | ---: | ---: |
| VehiDE, 2,322 images, box AP50 | 0.225 | **0.242** |
| VehiDE, mask AP50 / AP50–95 | 0.197 / 0.095 | **0.206 / 0.100** |
| VehiDE, mask precision / recall | 0.320 / 0.230 | 0.314 / **0.253** |
| VehiDE, mean dent and scratch mask AP50 | 0.062 | **0.070** |
| CarDD test, 373 images, box AP50 | 0.408 | **0.429** |
| CarDD test, mask AP50 / AP50–95 | 0.384 / 0.232 | **0.410 / 0.244** |

The six-epoch final run resumed YOLO11n-seg on the RTX 4070 Laptop GPU. It used 1,250 images at 608 pixels, batch 8, AMP, AdamW at 0.00045, mask ratio 2, patience 2, seed 42, and a six-minute training budget. The training call took 381 seconds. Both checkpoints were evaluated at 416 pixels. CarDD used four compatible classes and excluded the earlier smoke-test image. An exact-byte audit found no duplicate between the eligible test photos and the other screened splits. Re-encoded duplicates remain possible.

In the 100-image VehiDE diagnostic at confidence 0.25 and box IoU 0.50, 104 of 113 scratches and 31 of 33 dents remained unmatched. The common failure was absence of an overlapping prediction. Two tears were called scratches. Small-instance recall was 7/111 versus 23/134 for larger boxes. The polygon audit confirmed 658/658 eligible unchanged contours and 698 valid normalized regions in its 280-image sample. Multipart conversion keeps only the largest exterior, and source overlays remain a potential shortcut.

The external ColCar YOLO11m ONNX scored 0.221 mask AP50 on a 100-image VehiDE development comparison, versus 0.304 for the local checkpoint at the same 640-pixel input. The external model's training overlap is unclear, so it stayed outside the CarDD holdout. On eight aligned CarDD validation crops from the previous production checkpoint, SmolVLM-256M returned zero correct category answers versus five from the detector. It abstained on both blank controls. This small VLM probe stayed separate from the evidence boundary.

## Intake and review

The 11 separately drafted scenarios verified 11/11 decision types, 10/11 exact routes, and 11/11 citation sets. For the fraud-review route, there were three true positives, seven true negatives and one false positive. The false positive occurred when the reported intake timestamp preceded the incident by one calendar day. The timestamp needs an authoritative timezone before that signal can justify stronger escalation.

The app test uploaded a real JPEG and a generated scanned PDF, verified OCR extraction of EUR 980 with a page reference, checked fraud routing and all citations, stored a reviewer note, and inspected the JSON and letter bytes served by the download widgets. Additional tests rekeyed a known claim and blocked reads of expected-outcome files at runtime. OCR, RAG and the two tabular models retain the results and limitations documented in the [optimization report](OPTIMIZATION.md).

Three separate reviews examined the trust boundary, file upload and review flow, and publication hygiene. All 27 tests passed after adding the server upload cap, suppressing rejected previews, and tying reviewer notes to an unchanged submission fingerprint. The runtime uses fixed rules and exact contract excerpts for claims. The offline VLM has no route into the EvidenceStore. Uploaded documents remain unverified statements, and a public deployment would require evidence authentication and stronger document-parser isolation.

## Submission

- [GitHub source and demo](https://github.com/carteeeltheboss/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge/tree/team-vericlaim)
- [Hugging Face checkpoints, card, and checksums](https://huggingface.co/carteeeltheboss/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge)
- [Beamer PDF](../latex/presentation.pdf) · [Seven-minute speaking plan](../latex/RUN_OF_SHOW.md)
- [Selection and per-class AP](final-model-selection.json) · [CarDD and development benchmark](final-vision-evaluation.json) · [Claim evaluation](final-claim-evaluation.json) · [VLM probe](final-vlm-probe.json)

ColCar and SmolVLM were loaded locally for experiments. Their checkpoints and the tabular fraud artifacts are optional research dependencies. For deployment, install the base application requirements plus Ultralytics, download the final segmentation checkpoint, and install Tesseract for scanned documents.
