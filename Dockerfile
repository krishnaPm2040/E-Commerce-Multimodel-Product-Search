
# ---- Base Stage ----
FROM python:3.12-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/home/appuser \
    HF_HOME=/home/appuser/.cache/huggingface \
    TORCH_HOME=/home/appuser/.cache/torch \
    XDG_CACHE_HOME=/home/appuser/.cache

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgl1 \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create application user with a real home directory
RUN groupadd -r appuser && \
    useradd -r -m -d /home/appuser -g appuser appuser

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt


# ---- Runtime Stage ----
FROM base AS runtime

# Copy application source code
COPY --chown=appuser:appuser . .

# Create application and model cache directories
RUN mkdir -p \
    /home/appuser/.cache/huggingface \
    /home/appuser/.cache/torch \
    /app/data/images \
    /app/models \
    "/app/models/ran and model/clip-fashion" \
    /app/embeddings \
    /app/logs \
    && chown -R appuser:appuser /home/appuser /app

USER appuser

EXPOSE 7860

HEALTHCHECK --interval=30s \
    --timeout=10s \
    --start-period=60s \
    --retries=3 \
    CMD curl -f http://localhost:7860/ || exit 1

CMD ["python", "-m", "app.app"]
