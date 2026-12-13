# HBU assistive pipeline: Streamlit UI (port 7860) + FastAPI (port 8000), CPU-only.
# python:3.12-slim matches the version the pinned requirements were resolved and tested
# with (several pins, e.g. numpy/pandas, no longer ship wheels for 3.10).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg \
    HBU_LOG_JSON=1 \
    HBU_PERCEPTION__DEVICE=cpu \
    YOLO_CONFIG_DIR=/tmp/Ultralytics \
    HF_HOME=/tmp/hf \
    PORT=7860 \
    API_PORT=8000

# OpenCV/MediaPipe runtime libs, ffmpeg for video, espeak-ng for offline pyttsx3 speech.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 ffmpeg espeak-ng \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces run containers as uid 1000.
RUN useradd -m -u 1000 user
WORKDIR /app

# CPU-only PyTorch first (much smaller than the default CUDA wheels), then the rest.
# ultralytics and mediapipe pull in opencv-python / opencv-contrib-python, which overwrite
# the same cv2 package as opencv-python-headless; keep only the headless build.
COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision \
    && pip install -r requirements.txt \
    && pip uninstall -y opencv-python opencv-contrib-python \
    && pip install --force-reinstall --no-deps opencv-python-headless==5.1.0.95

COPY --chown=user:user . .
RUN pip install --no-deps . && chown -R user:user /app

USER user
# Bake the demo assets into the image: synthetic tea videos, the trained activity
# classifier, and (best effort) the detector + hand model weights.
RUN python scripts/make_synthetic_video.py \
    && python scripts/build_dataset.py --no-real \
    && python scripts/train_classifier.py \
    && (python scripts/prefetch_models.py || echo "model prefetch failed; models download on first use")

EXPOSE 7860 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"API_PORT\",\"8000\")}/health', timeout=4)"

CMD ["bash", "deploy/start.sh"]
