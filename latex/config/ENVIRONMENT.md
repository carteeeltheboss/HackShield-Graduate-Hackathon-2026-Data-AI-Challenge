# Recorded environment

| Component | Version or setting |
| --- | --- |
| Host | Windows, Intel Core i7-14700HX, 28 logical cores, 31.71 GiB RAM |
| GPU | GeForce RTX 4070 Laptop GPU, 8,188 MiB VRAM |
| Trainer-reported GPU usage | 0.805 GB first, 1.19 GB refined, 2.39 GB final |
| Python and CUDA | Python 3.12.10, PyTorch 2.7.1+cu126, Torchvision 0.22.1+cu126 |
| Vision | Ultralytics 8.4.233, PyCOCOtools 2.0.11, Shapely 2.2.0 |
| Data and ML | NumPy 2.5.4, pandas 3.1.0, scikit-learn 1.9.1, XGBoost 3.4.1 |
| Application | Streamlit 1.66.1, Pillow 13.0.0, pypdf 7.3.1, PyMuPDF 2.0 |
| OCR | Tesseract 5.5.3.20260724, English benchmark, page segmentation mode 11 |
| Slide build | TeX Live 2026, pdfLaTeX and Latexmk |

GPU usage is the largest value displayed by the training logs. The YAML snapshots preserve the trainer parameters and use portable labels for local paths.
