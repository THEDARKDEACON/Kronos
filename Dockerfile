# Kronos Quant Pipeline - Production Dockerfile
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=America/New_York
ENV KRONOS_STATE_DIR=/app/state

RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    git \
    libgomp1 \
    tzdata \
    && ln -snf /usr/share/zoneinfo/$TZ /etc/localtime \
    && echo $TZ > /etc/timezone \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# requirements.lock is not a real lock (unpinned torch/numpy/pandas), so the
# image installs the slim set directly. Pin versions there for reproducible builds.
COPY requirements-slim.txt ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements-slim.txt

COPY . .

RUN mkdir -p state/cache state/ic state/signals/panel state/archive state/runs state/experiments \
    data/cache cache logs

VOLUME ["/app/state"]

HEALTHCHECK --interval=60s --timeout=10s --start-period=40s --retries=3 \
    CMD python3 -c "import pipeline.core; print('OK')" || exit 1

CMD ["python3", "scripts/run_production.py"]
