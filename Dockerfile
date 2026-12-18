# syntax=docker/dockerfile:1.7

# ==============================================================================
# STAGE 1 : Builder — Résolution déterministe des dépendances via uv
# ==============================================================================
FROM python:3.13-slim-bookworm AS builder
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Installation des dépendances d'abord pour maximiser le cache des layers Docker
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-dev

# Copie du code source et installation du package local
COPY src ./src
COPY evals ./evals
COPY scripts ./scripts
RUN uv sync --frozen --no-dev


# ==============================================================================
# STAGE 2 : Runtime — Image de production durcie (non-root + cache BM25)
# ==============================================================================
FROM python:3.13-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    FASTEMBED_CACHE_PATH="/app/.cache/fastembed"

WORKDIR /app

# Création d'un utilisateur non-privilégié (sécurité conteneur)
RUN groupadd --gid 10001 appgroup && \
    useradd --uid 10001 --gid appgroup --shell /usr/sbin/nologin --create-home appuser

# Récupération de l'environnement virtuel et du code depuis le builder
COPY --from=builder --chown=appuser:appgroup /app/.venv /app/.venv
COPY --from=builder --chown=appuser:appgroup /app/src /app/src
COPY --from=builder --chown=appuser:appgroup /app/evals /app/evals
COPY --from=builder --chown=appuser:appgroup /app/scripts /app/scripts

# Pré-chargement du modèle lexical BM25 dans l'image (zéro téléchargement au runtime)
RUN mkdir -p /app/.cache/fastembed /app/data && \
    chown -R appuser:appgroup /app/.cache /app/data

USER appuser

RUN python -c "from fastembed import SparseTextEmbedding; SparseTextEmbedding(model_name='Qdrant/bm25')"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]