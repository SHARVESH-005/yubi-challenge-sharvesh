# Pinned by digest: the image the benchmarks were run against.
FROM python:3.13.18-slim-bookworm@sha256:f0fa218d5b06f9b9235024fa061cde2cb141f726de52134471053d2d9b5324a3

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src

WORKDIR /app
COPY requirements.txt requirements-dev.txt ./
RUN pip install -r requirements-dev.txt

COPY pyproject.toml ./
COPY src ./src
COPY policies ./policies
COPY config ./config
COPY data/labelled ./data/labelled
COPY tests ./tests

RUN useradd --create-home --uid 10001 auditor && mkdir -p /app/out && chown auditor /app/out
USER auditor

# Offline end-to-end run on sample data (mock judge, no API key needed).
# Tests: docker run --rm voiceguard python -m pytest
CMD ["python", "-m", "voiceguard", "all", "--out", "/app/out"]
