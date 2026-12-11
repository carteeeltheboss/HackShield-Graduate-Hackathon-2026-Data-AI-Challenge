---
license: agpl-3.0
library_name: ultralytics
pipeline_tag: image-segmentation
tags:
  - yolov11
  - instance-segmentation
  - vehicle-damage
  - vehide
  - hackathon
---

# VeriClaim | Vehicle Damage Segmentation

**Team `teamctb` · HANFAOUI Karim · KAFIF Imane**

HackShield Graduate Hackathon 2026 · Data & AI Challenge

Seven damage classes. A compact checkpoint. Every prediction can be traced to a region in the uploaded photo and inspected by a reviewer.

| Evaluation set | Box AP50 | Mask AP50 | Mask AP50–95 |
| --- | ---: | ---: | ---: |
| VehiDE validation, 2,322 cleaned images, seven classes | **0.242** | **0.206** | **0.100** |
| CarDD held-out test, 373 images, four mapped classes | **0.429** | **0.410** | **0.244** |

The CarDD overlap covers scratch, dent, shattered glass, and broken lamp. VehiDE supplied all fine-tuning images. The VehiDE evaluation includes the checkpoint-selection slice. One previously inspected CarDD smoke-test image was excluded from the held-out comparison. The sample uses two different taxonomies, so the rows measure different tasks.

## Files

| File | Use |
| --- | --- |
| [`deployed.pt`](https://huggingface.co/carteeeltheboss/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge/resolve/main/deployed.pt) | Ultralytics inference and further fine-tuning |
| [`deployed.torchscript`](https://huggingface.co/carteeeltheboss/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge/resolve/main/deployed.torchscript) | Verified TorchScript export at 416 × 416 |
| [`model-selection.json`](https://huggingface.co/carteeeltheboss/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge/resolve/main/model-selection.json) | Checkpoint selection and per-class VehiDE results |
| [`vision-evaluation.json`](https://huggingface.co/carteeeltheboss/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge/resolve/main/vision-evaluation.json) | CarDD transfer results, exact-duplicate audit, and failure breakdown |
| [`SHA256SUMS.txt`](https://huggingface.co/carteeeltheboss/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge/resolve/main/SHA256SUMS.txt) | Download integrity |

## Quick inference

```bash
python -m pip install ultralytics==8.4.233 huggingface_hub
```

```python
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

checkpoint = hf_hub_download("carteeeltheboss/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge", "deployed.pt")
result = YOLO(checkpoint).predict("vehicle.jpg", imgsz=416, conf=0.45)[0]
print(result.boxes)
result.save(filename="vehicle-damage.jpg")
```

For [the VeriClaim application](https://github.com/carteeeltheboss/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge/tree/teamctb), download `deployed.pt` into `artifacts/vision/`. Tesseract uses its upstream language packs. Contract search and fraud triage run locally without additional model weights.

## What the checkpoint predicts

| VehiDE code | Label |
| --- | --- |
| `be_den` | Broken lamp |
| `mat_bo_phan` | Missing part |
| `mop_lom` | Dent |
| `rach` | Tear |
| `thung` | Puncture |
| `tray_son` | Paint scratch |
| `vo_kinh` | Broken glass |

Training resumed from an earlier YOLO11n-seg transfer run on a GeForce RTX 4070 Laptop GPU with 8,188 MiB VRAM. The final pass used six timed epochs, 1,250 images, 608-pixel training, AMP, batch 8, AdamW at 0.00045, patience 2, and mask ratio 2. Half the training subset was reserved for images containing small dents or scratches.

## Use limits

Thin scratches and subtle dents are frequently missed. Reflections, cropping, illumination, and new camera viewpoints can affect predictions. VeriClaim uses a display threshold of 0.45 and requires visual agreement with the declared damage type at 0.70 or above before model evidence can support automatic approval. Contract, document, consistency, and citation checks still apply. Human review is the fallback for uncertain evidence.

The VLM probe, external benchmarks, and incompatible tabular fraud experiments are separate research artifacts. The model repository contains the files required for damage inference. See [source and evaluation](https://github.com/carteeeltheboss/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge/tree/teamctb), the [Ultralytics license](https://www.ultralytics.com/license), [VehiDE dataset listing](https://www.kaggle.com/datasets/hendrichscullen/vehide-dataset-automatic-vehicle-damage-detection), and [CarDD dataset](https://cardd-ustc.github.io/).
