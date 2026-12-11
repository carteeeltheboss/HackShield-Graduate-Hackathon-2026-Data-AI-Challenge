"""Verify the published checkpoint and start Streamlit after CPU inference works."""

import hashlib
import io
import logging
import os
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

from PIL import Image

from .vision import analyze_image


MODEL_URL = (
    "https://huggingface.co/carteeeltheboss/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge/"
    "resolve/11dfa0cdd9689a0a879b4f9307f15f05e02d9ea1/deployed.pt"
)
# Pinned from SHA256SUMS.txt at the same Hugging Face revision.
MODEL_SHA256 = "eb11ddcf404dd9dc5b440a71beb171a0886da53a5ff1ae17ea687e8731529423"
logger = logging.getLogger("vericlaim.startup")


def file_sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def ensure_checkpoint(path):
    if path.is_file():
        if file_sha256(path) == MODEL_SHA256:
            logger.info("Using cached checkpoint (SHA-256 verified)")
            return
        logger.warning("Cached checkpoint failed SHA-256 verification; downloading a replacement")

    logger.info("Downloading deployed.pt from Hugging Face")
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".deployed-", delete=False) as target:
        temporary_path = Path(target.name)
    try:
        with urlopen(MODEL_URL, timeout=30) as response, temporary_path.open("wb") as target:
            shutil.copyfileobj(response, target)
        if file_sha256(temporary_path) != MODEL_SHA256:
            raise ValueError("Downloaded deployed.pt failed SHA-256 verification")
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
    logger.info("Downloaded checkpoint passed SHA-256 verification")


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        ensure_checkpoint(Path(os.environ["VERICLAIM_VISION_MODEL"]))
        image = io.BytesIO()
        Image.new("RGB", (128, 128), "white").save(image, format="PNG")
        analyze_image("startup.png", image.getvalue())
    except Exception:
        logger.exception("Damage model initialization failed. Streamlit will not start.")
        return 1

    from streamlit.web.cli import main as streamlit

    logger.info("CPU damage model ready; starting VeriClaim at http://localhost:8501")
    streamlit(["run", "app.py"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
