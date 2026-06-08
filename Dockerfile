# ---- Build stage ----
FROM python:3.11-slim AS builder

WORKDIR /build

# Install build dependencies
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir --prefix=/install -r requirements.txt


# ---- Runtime stage ----
FROM python:3.11-slim AS runtime

# Security: run as non-root user
RUN groupadd --gid 1001 aether \
    && useradd --uid 1001 --gid aether --no-create-home --shell /bin/false aether

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy application source
COPY --chown=aether:aether core/       ./core/
COPY --chown=aether:aether models/     ./models/
COPY --chown=aether:aether workers/    ./workers/
COPY --chown=aether:aether processors/ ./processors/
COPY --chown=aether:aether main.py     ./main.py

USER aether

# Expose no ports — this is a worker (consumer) service.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app

HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD python -c "import redis; r = redis.from_url('${REDIS_URL:-redis://localhost:6379/0}'); r.ping()" || exit 1

CMD ["python", "main.py"]

