# Kronos Quant Pipeline - Production Dockerfile
FROM python:3.10-slim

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

COPY requirements-slim.txt requirements.txt requirements.lock ./
RUN pip install --no-cache-dir --upgrade pip && \
    if [ -f requirements.lock ] && grep -qv '^#' requirements.lock | head -1 | grep -q '=='; then \
      pip install --no-cache-dir -r requirements.lock; \
    else \
      pip install --no-cache-dir -r requirements-slim.txt; \
    fi

COPY . .

RUN mkdir -p state/cache state/ic state/signals/panel state/archive state/runs state/experiments \
    data/cache cache logs

VOLUME ["/app/state"]

HEALTHCHECK --interval=60s --timeout=10s --start-period=40s --retries=3 \
    CMD python3 -c "import pipeline.core; print('OK')" || exit 1

CMD ["python3", "scripts/run_production.py"]
