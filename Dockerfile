# syntax=docker/dockerfile:1
# Reproducible image: pinned base tag + hash-locked dependencies (pip --require-hashes).
FROM python:3.11.9-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src \
    HYPOTHESIS_STORAGE_DIRECTORY=/tmp/hypothesis

WORKDIR /app

COPY requirements.lock .
RUN pip install --require-hashes --no-deps -r requirements.lock

COPY pyproject.toml README.md ./
COPY src ./src
COPY tests ./tests
COPY data ./data

RUN useradd --create-home --uid 10001 app && mkdir -p /app/out && chown app:app /app/out
USER app

ENTRYPOINT ["python", "-m", "bondengine"]
CMD ["demo"]
