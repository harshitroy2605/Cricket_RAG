# Third Umpire web service (Phase 7). Build after `python scripts/export_index.py`:
#   docker build -t third-umpire .
#   docker run --env-file .env -e TU_QDRANT_PATH=/app/data/index -p 8000:8000 third-umpire
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    FASTEMBED_CACHE_PATH=/app/models \
    TU_ENV=prod \
    TU_QDRANT_PATH=/app/data/index

RUN pip install --no-cache-dir uv
WORKDIR /app

# 1. Dependencies only (cached unless pyproject/uv.lock change). No dev, experiment or
#    pipeline groups: the service needs neither pytest, MLflow nor dbt.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-default-groups --no-install-project

# 2. The embedding model, downloaded once at build time so start-up needs no network.
RUN uv run --no-sync python -c "from fastembed import TextEmbedding; TextEmbedding('snowflake/snowflake-arctic-embed-m')"

# 3. Code, configuration and the exported index.
COPY src ./src
COPY config ./config
COPY sources ./sources
COPY data/index ./data/index
RUN uv sync --frozen --no-default-groups

EXPOSE 8000
CMD ["uv", "run", "--no-sync", "uvicorn", "third_umpire.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
