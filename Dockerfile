# ══════════════════════════════════════════════
#  Neuro Idea Grader
#
#  CPU image. The previous base (nvidia/cuda:11.8) required an NVIDIA
#  runtime on the host, which no managed container platform provides by
#  default — it could only run on a GPU box. This image runs anywhere;
#  see the GPU note at the bottom for the CUDA variant.
# ══════════════════════════════════════════════

FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app \
    PIP_NO_CACHE_DIR=1 \
    # Keep model downloads inside the image layer / mounted volume.
    HF_HOME=/app/.cache/huggingface

# ffmpeg + libsndfile are needed by librosa/soundfile to decode audio;
# libgomp is needed by scikit-learn and torch.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg libsndfile1 libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY . .

RUN mkdir -p data/raw/kaggle data/processed models/final .cache/huggingface

# Bake the sentence-transformers weights in so the first request is not a
# 90 MB download; the app still works without this if the layer is skipped.
RUN python -c "from sentence_transformers import SentenceTransformer; \
    SentenceTransformer('all-MiniLM-L6-v2')" || \
    echo "model prefetch skipped — will download on first run"

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -fsS http://localhost:8501/_stcore/health || exit 1

# $PORT lets managed hosts (Render, Fly, Cloud Run) inject their own port.
CMD ["sh", "-c", "streamlit run src/output/app.py \
     --server.port=${PORT:-8501} --server.address=0.0.0.0"]

# ── GPU variant ───────────────────────────────────────────────
# Swap the base image for nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04,
# install python3.12, and install torch from the cu118 index:
#   pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu118
# Then run with `--gpus all`. The app auto-detects CUDA and reports the
# device it picked in the pipeline report.
