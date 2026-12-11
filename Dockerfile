FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    VERICLAIM_VISION_MODEL=/models/deployed.pt \
    VERICLAIM_VISION_DEVICE=cpu \
    VERICLAIM_OCR_LANG=eng+fra \
    OMP_THREAD_LIMIT=2 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    YOLO_AUTOINSTALL=false \
    YOLO_CONFIG_DIR=/home/vericlaim/.config/Ultralytics

RUN sed -i 's|http://deb.debian.org|https://cdn-aws.deb.debian.org|g' /etc/apt/sources.list.d/debian.sources \
    && apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 tesseract-ocr tesseract-ocr-eng tesseract-ocr-fra \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 --user-group vericlaim \
    && install -d -o vericlaim -g vericlaim /models

WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch==2.7.1 torchvision==0.22.1 \
    && python -m pip install --no-cache-dir -r requirements.txt ultralytics==8.4.233 'pi-heif>=1,<2' \
    && python -m pip check

COPY app.py .
COPY .streamlit/ .streamlit/
COPY vericlaim/ vericlaim/
COPY contracts/ contracts/
COPY data/sample-claim/ data/sample-claim/
COPY data/synthetic-dataset/ data/synthetic-dataset/

ENV YOLO_OFFLINE=true STREAMLIT_LOGGER_HIDE_WELCOME_MESSAGE=true
USER vericlaim
EXPOSE 8501
HEALTHCHECK --interval=5s --timeout=3s --start-period=60s --retries=3 \
    CMD ["python", "-c", "from urllib.request import urlopen; assert urlopen('http://127.0.0.1:8501/_stcore/health', timeout=2).read() == b'ok'"]
CMD ["python", "-m", "vericlaim.docker_start"]
