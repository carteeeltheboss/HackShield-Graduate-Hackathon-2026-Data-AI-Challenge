# VeriClaim Hackathon

**An evidence-backed triage desk for motor insurance claims.**

**Team `teamctb` · HANFAOUI Karim · KAFIF Imane** · HackShield Graduate Hackathon 2026

[![Model on Hugging Face](https://img.shields.io/badge/Hugging%20Face-Model%20weights-yellow)](https://huggingface.co/carteeeltheboss/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge)
[![Beamer deck](https://img.shields.io/badge/Beamer-Technical%20deck-155b78)](latex/presentation.pdf)
[![Evaluation](https://img.shields.io/badge/Results-Final%20evaluation-176b68)](results/FINAL_DELIVERY.md)

| Review the decision | Inspect the evidence | Run the model |
| --- | --- | --- |
| The sample collision yields **EUR 1,550** after the deductible. | Every decision cites existing evidence IDs and exact clause excerpts. | The final checkpoint reaches **0.206 mask AP50** on VehiDE and **0.410** on the four mapped CarDD classes. |

Start with the [submission checklist](SUBMISSION.md), the [architecture](ARCHITECTURE.md), the [seven-minute demo](latex/RUN_OF_SHOW.md), or the [model card](release/MODEL_CARD.md).

VeriClaim est un prototype de tri et d'arbitrage de sinistres d'assurance. Le systeme recoit un dossier de sinistre automobile et produit une decision traceable, un score de risque de fraude et un projet de lettre.

Ce depot est le kit de depart des equipes. Il contient le sujet, le perimetre recommande, les contrats d'echange, un dossier de demonstration et la grille d'evaluation.

## Run VeriClaim with Docker

From the repository root, with Docker running and Compose available, run:

```sh
docker compose up --build
```

Open [VeriClaim](http://localhost:8501). The single service runs on CPU with English and French OCR. The first build pulls packages, and the first successful startup downloads the public damage checkpoint. Docker retains the verified checkpoint in the `model-weights` volume across restarts and `docker compose down`. Startup verifies SHA-256 and runs an actual inference before serving requests. Download, checksum and model errors stop startup and appear in `docker compose logs vericlaim`.

Choose `CLM-SYN-001` to see the covered amount, policy clauses, evidence and export controls. Choose `CLM-SYN-002` to exercise human review. Review notes are scoped to the browser session. The service uses local processing after startup and requires no account, GPU or paid API. Its published port exposes the demo without an authentication layer. Use synthetic files for the demo.

The [Hugging Face model card](release/MODEL_CARD.md) declares AGPL-3.0 for the checkpoint. That license permits redistribution subject to its conditions, including applicable corresponding-source obligations. Docker fetches weights from the existing release into the local volume. The earlier audit could not independently confirm the exact VehiDE archive grant, and this repository has no repository-wide license grant. Those points remain open for republishing a bundled image or checkpoint. See the [Ultralytics license](https://www.ultralytics.com/license), [AGPL text](https://www.gnu.org/licenses/agpl-3.0.html), and [dataset audit](results/SUBMISSION_COMPLIANCE.md#dataset-provenance-and-licensing).

### Docker validation

Measured from a clean clone on Docker Desktop with a Linux AMD64 engine and an Intel Core i7-14700HX. Startup times run from container start to the HTTP listener and exclude image builds.

| Measurement | Result |
| --- | --- |
| Initial build / dependency-cached rebuild | 3 min 12 s / 3.2 s |
| Image size reported by Docker | 702 MB content / 3.12 GB local disk usage |
| Empty-volume start / cached restart | 4.2 s / 2.2 s |
| Checkpoint cache | 6.0 MB, checksum verified, same file on restart |
| Automated tests | 28 portable tests passed in the Docker environment, 2 research-data tests skipped. All 30 passed in the full workspace. |

The image returned HTTP 200 and a healthy status. With networking disabled, the built image processed all four official claims, detected damage on a locally mounted real vehicle photo, extracted EUR 980 from a French scanned PDF, retrieved and validated policy clauses, produced a fraud score and review route, and exported the JSON report and response letter. A separate offline run with an empty cache exited with code 1 before opening the app. Linux AMD64 is the verified platform.

## Run VeriClaim locally

For development without Docker, use Python 3.12 from the repository root.

```powershell
py -3.12 -m pip install -r requirements.txt
py -3.12 -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

For vehicle-photo inference, install Ultralytics and download the verified checkpoint from [Hugging Face](https://huggingface.co/carteeeltheboss/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge).

```powershell
py -3.12 -m pip install ultralytics==8.4.233 huggingface_hub
hf download carteeeltheboss/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge deployed.pt --local-dir artifacts/vision
```

Open [VeriClaim locally](http://127.0.0.1:8501). Select `CLM-SYN-001` and assess the claim to see the coverage, deductible, evidence and draft letter. Choose `CLM-SYN-002` to try the review queue. The base install runs all organizer fixtures using their supplied assets. For scanned PDFs or image documents, install Tesseract and put its executable on `PATH` or set `TESSERACT_CMD`. Set `VERICLAIM_OCR_LANG` to `eng+fra` for the bilingual dictionaries when both are installed. The OCR benchmark used `eng`.

The [final report](results/FINAL_DELIVERY.md) covers the deployed model and the held-out CarDD transfer check. The [optimization report](results/OPTIMIZATION.md) covers the earlier retrieval, OCR and latency comparison. The app loads the final checkpoint from `artifacts/vision/deployed.pt`. A raster detection can support automatic approval only when its damage type matches the declaration at confidence 0.70 or higher. Other decision checks still apply.

Uploaded claims use the structure in [claims.json](data/synthetic-dataset/claims.json). Enter an existing `policy_id` from the [catalog](data/synthetic-dataset/policies.json) and supply attachments through the upload controls. Use synthetic claims when demonstrating the application. Review notes are scoped to the browser session and included in its downloaded report.

### Reproduce preprocessing, training and evaluation

The notebook commands use the default Jupyter kernel. In a multi-environment installation, select the kernel that uses the same Python as the project.

```powershell
py -3.12 -m pip install -r requirements-ml.txt
# Windows and NVIDIA CUDA 12.6, if the existing PyTorch install is CPU-only
py -3.12 -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
# For a new data workspace, first prepare the downloaded archives per data/README.md.
jupyter nbconvert --to notebook --execute --inplace notebooks/02_preprocessing.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_fraud_modeling.ipynb
New-Item -ItemType Directory -Force artifacts/vision | Out-Null
curl.exe -fL https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-seg.pt -o artifacts/vision/yolo11n-seg.pt
py -3.12 -m vericlaim.train_vision --epochs 3 --minutes 4.5 --batch 8
py -3.12 -c "from ultralytics import YOLO; YOLO('artifacts/vision/best.pt').export(format='torchscript', imgsz=416, device='cpu')"
py -3.12 -m vericlaim.evaluate
jupyter nbconvert --to notebook --execute --inplace notebooks/04_evaluation.ipynb
py -3.12 -m pytest -q tests
```

Run preprocessing on the same volume as the source images to use hard links. Its outputs are in `data/processed/`. The vision run selects CUDA when available. `--minutes` sets the training budget, and Ultralytics adapts the initial `--epochs` schedule to that budget. Final evaluation runs after training. Use `--evaluate-only` to reuse the existing checkpoint, and use `--device cpu --train-images 300` for a shorter CPU experiment. The app falls back to `artifacts/vision/best.pt` when a refined checkpoint has yet to be promoted. It routes unreadable photos or unavailable checkpoints to review. `VERICLAIM_VISION_MODEL` and `VERICLAIM_VISION_DEVICE` override the model path and device.

### Reproduce the optimization pass

```powershell
py -3.12 -m vericlaim.train_vision --refine --weights artifacts/vision/best.pt --output-dir artifacts/vision-refined --epochs 12 --minutes 8 --train-images 1650 --train-size 512 --eval-size 416 --batch 8
py -3.12 -m vericlaim.vision_checks
py -3.12 -m vericlaim.benchmark_ocr
# Optional with RapidOCR installed
py -3.12 -m vericlaim.benchmark_ocr --limit 10 --rapid --output results/ocr-alternatives-subset.json
# Promote only after comparing the validation scores.
Copy-Item artifacts/vision-refined/best.pt artifacts/vision/deployed.pt
py -3.12 -m vericlaim.validate_workflows --checkpoint artifacts/vision/deployed.pt --label after
py -3.12 -m vericlaim.evaluate
py -3.12 -m pytest -q tests
```

The expanded retrieval benchmark uses [fixed questions](tests/fixtures/retrieval_questions.json), including out-of-scope queries. The multimodal latency runner uses existing VehiDE and CarDD test photos with generated, scanned PDF claims. Run GPU comparisons sequentially for comparable latency. Set `VERICLAIM_VISION_DEVICE=cpu` for the workflow runner on a CPU-only machine.

The local optimization artifacts include `artifacts/optimization/baseline-source.zip`. To replay the original workflow beside the refinement, expand that archive at the repository root and run `py -3.12 -m vericlaim.validate_workflows --package vericlaim_before --checkpoint artifacts/vision/best.pt --label before`.

### Final reproduction and delivery

```powershell
py -3.12 -m vericlaim.train_vision --focus-small --weights artifacts/vision-refined/best.pt --output-dir artifacts/vision-final-candidate --epochs 12 --minutes 6 --train-images 1250 --train-size 608 --eval-size 416 --batch 8
py -3.12 -m vericlaim.final_vision_eval
py -3.12 -m vericlaim.final_claim_evaluation
py -3.12 -m pytest -q tests
py -3.12 latex/build.py
```

The CarDD transfer evaluation and real-photo integration test require the local research datasets. The scanned-document test requires Tesseract. Public notebooks retain aggregate outputs. Run their image cells locally to regenerate licensed dataset previews. Load operator-supplied model files only from a trusted release, and compare the published [checksums](https://huggingface.co/carteeeltheboss/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge/resolve/main/SHA256SUMS.txt).

See the [evaluation report and demo plan](results/REPORT.md), [architecture](ARCHITECTURE.md#local-implementation) and [dataset notes](data/README.md). The selected fraud pipelines are saved in `artifacts/fraud/`; the application scores structured evidence because the training features are unavailable at claim intake. The organizer’s EvidenceStore schema remains authoritative. The [decision schema](contracts/decision.schema.json) adopts the organizer’s example fields and adds `clause_ids` so decision citations can all resolve to EvidenceStore IDs.

The [submission compliance report](results/SUBMISSION_COMPLIANCE.md) documents fresh-clone verification, mandatory metrics, cost assumptions and dataset terms. Run `py -3.12 -m vericlaim.submission_check` with the local research assets to reproduce the expanded evaluation without training.

## Demarrage rapide

1. Lire [BRIEF.md](BRIEF.md), puis choisir un niveau d'ambition.
2. Prendre connaissance du contrat [contracts/evidence-store.schema.json](contracts/evidence-store.schema.json).
3. Executer la chaine sur [data/sample-claim](data/sample-claim/).
4. Mesurer le resultat avec [EVALUATION.md](EVALUATION.md).
5. Pour noter les equipes, suivre [EVALUATOR_GUIDE.md](EVALUATOR_GUIDE.md).
6. Completer [SUBMISSION.md](SUBMISSION.md) avant la soutenance.
7. Pour le workflow des branches et les acces directs, suivre [COLLABORATION.md](COLLABORATION.md).
8. Pour les resultats et metriques a fournir, suivre [RESULTS_EXPECTATIONS.md](RESULTS_EXPECTATIONS.md).

## Travail demande aux equipes

Construire un prototype qui transforme un dossier de sinistre automobile en decision exploitable et verifiable.

Le prototype doit au minimum :

- recevoir et valider un dossier de sinistre ;
- analyser au moins deux modalites, par exemple formulaire + image ou formulaire + document ;
- produire des conclusions structurees dans l'EvidenceStore ;
- rechercher les clauses pertinentes du contrat et citer les preuves utilisees ;
- calculer un score de risque de fraude avec des signaux explicables ;
- prendre une decision ou orienter le dossier vers une revue humaine ;
- gerer au moins un fichier manquant, une information contradictoire ou une sortie invalide ;
- fournir une demonstration, des tests et des mesures ;
- documenter les choix techniques, les limites, la latence et le cout estime.

Les equipes peuvent choisir le niveau de base, intermediaire ou avance decrit dans [BRIEF.md](BRIEF.md). Elles doivent privilegier une chaine complete et mesuree plutot qu'une couverture superficielle de toutes les modalites.

## Dataset principal recommande

Le projet recommande **VehiDE** pour l'analyse des dommages automobiles. Il contient environ 13 945 photos haute resolution et plus de 32 000 instances annotees. La page du dataset indique une licence Apache 2.0. Les instructions de telechargement reproductibles sont dans [data/vehide/README.md](data/vehide/README.md).

Les images ne sont pas incluses dans GitHub en raison de leur taille ; chaque equipe les telecharge localement.

Le pack de cas synthetiques inclut aussi des declarations, polices, clauses de contrat et resultats attendus pour tester le flux complet : [data/synthetic-dataset/README.md](data/synthetic-dataset/README.md).



## Principes non negociables

- Les donnees de demonstration sont synthetiques : ne jamais deposer de donnees personnelles reelles.
- L'arbitre ne lit que l'EvidenceStore, jamais les pieces brutes.
- Toute affirmation de decision doit citer un `evidence_id` existant.
- Une sortie invalide doit etre rejetee explicitement et rester observable.
- Les secrets restent dans un fichier `.env` local et ne sont jamais commites.

## Structure

```text
BRIEF.md                 Sujet et objectifs
ARCHITECTURE.md          Architecture cible et flux de demo
DATASETS.md              Donnees autorisees et regles de confidentialite
EVALUATION.md            Mesures et grille de notation
SUBMISSION.md            Checklist de rendu des equipes
EVALUATOR_GUIDE.md       Procedure de notation commune
contracts/               Contrats JSON de l'interface entre agents
data/sample-claim/       Dossier synthetique de demonstration
data/synthetic-dataset/  Cas, polices et contrat synthetiques
data/vehide/             Instructions pour le dataset image principal
```

## Services optionnels

Une implementation locale est acceptable. Les services suivants sont facultatifs : un fournisseur LLM, Supabase pour la persistance et Langfuse pour la tracabilite. Les equipes doivent documenter leurs choix et les limites de leur prototype.

## Licence des donnees

Chaque equipe doit verifier la licence des jeux de donnees externes utilises et l'indiquer dans sa presentation. Le dossier `data/sample-claim` est synthetique et fourni uniquement pour la demonstration.
