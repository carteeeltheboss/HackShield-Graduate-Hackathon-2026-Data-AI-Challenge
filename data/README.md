# Datasets

Original ZIPs are in `raw_download/`. Sizes below are extracted file sizes in decimal units. The archives and extracted datasets are Git-ignored. Original data files and supplied splits were preserved. Only macOS metadata was skipped.

| Folder | Source archive | Files | Size | Contents |
| --- | --- | ---: | ---: | --- |
| `vehide/` | `archive.zip` | 13,947 | 2.35 GB | Vehicle damage photos and VIA polygon annotations. Train is in `image/image/` (11,621 image files) with `0Train_via_annos.json`. Validation is in `validation/validation/` (2,324 image files) with `0Val_via_annos.json`. |
| `cardd/` | `CarDD_release.zip` | 16,007 | 6.13 GB | `CarDD_COCO/` has `train2017/`, `val2017/`, `test2017/` and `annotations/`. `CarDD_SOD/` has the same split sizes (2,816 train, 810 validation, 374 test) with images, masks, edge maps and split lists. |
| `funsd/` | `dataset.zip` | 398 | 27.76 MB | Form scans in `training_data/` (149) and `testing_data/` (50). Each split has `images/` and matching JSON files under `annotations/`. |
| `fraud_oracle/` | `archive (1).zip` | 1 | 3.62 MB | `fraud_oracle.csv` contains 15,420 tabular auto claims. |
| `claims_fraud_2021/` | `archive (2).zip` | 2 | 4.22 MB | `training data/training data.csv` has 17,998 rows. `test_2021.csv` has 12,002 rows. |

## Labels and integrity

- VehiDE uses `be_den`, `mat_bo_phan`, `mop_lom`, `rach`, `thung`, `tray_son` and `vo_kinh`. All 13,945 images have annotation records, with 36,081 polygons. There are 13 exact duplicate groups within training and five spanning training and validation. The five cross-split groups can leak into evaluation.
- VehiDE has 16 images that failed decoding (14 train and two validation). All 16 match the source ZIP byte for byte. It also has 304 readable PNGs with a `.jpg` extension and two readable JPEGs flagged by the end-marker check. Their original files, names, annotations and splits were preserved.
- CarDD COCO labels are `crack`, `dent`, `glass shatter`, `lamp broken`, `scratch` and `tire flat`. Its 4,000 JPEGs are byte-identical across the COCO and SOD layouts for the same splits. Six exact duplicate PNG groups span SOD splits, three for masks and three for edge maps.
- FUNSD labels are `answer`, `header`, `other` and `question`.
- Fraud Oracle uses `FraudFound_P` and the 2021 claims training table uses `fraud`. Both use `0` and `1`. The 2021 test table is unlabeled.

All extracted ZIP members passed CRC checks. Each image has its expected annotation, mask or edge map where applicable. The three CSV files had no malformed rows, exact duplicate rows or repeated record IDs. The 2021 training and test claim IDs do not overlap. The image audit checks file signatures and end markers, then decodes flagged files with Pillow when available.

The organizers' [sample claim](sample-claim/) and [synthetic dataset](synthetic-dataset/README.md) remain in Git. They include the demo claim and four labeled scenarios with synthetic policies, contract clauses and expected outcomes.

Run `python data/prepare_datasets.py` from the repository root to extract and check the downloads. Use `--check-only` for the image and annotation pairing checks and CSV checks on files already extracted. Exact image duplicates are checked during extraction.
