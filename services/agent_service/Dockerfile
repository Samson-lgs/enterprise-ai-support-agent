FROM python:3.12-slim AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /build

RUN apt-get update \
    && apt-get install --no-install-recommends -y build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY services/ ./services/
COPY agents/ ./agents/

RUN python -m pip download --no-cache-dir --only-binary=:all: --no-deps \
        --dest=/wheels --index-url https://download.pytorch.org/whl/cpu \
        "torch==2.14.1+cpu" \
    && printf 'torch==2.14.1+cpu\n' > /tmp/pip-constraints.txt \
    && python -m pip wheel --no-cache-dir --wheel-dir=/wheels \
        --find-links=/wheels --constraint=/tmp/pip-constraints.txt \
        ".[services,adk,adk-local]" \
    && python -m pip install --no-cache-dir --no-index --find-links=/wheels \
        --prefix=/install "rag_core[services,adk,adk-local]==0.1.0"

FROM python:3.12-slim AS runtime

ENV HOME=/home/app \
    HF_HUB_DISABLE_TELEMETRY=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install --no-install-recommends -y ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --create-home \
        --home-dir /home/app --shell /usr/sbin/nologin app \
    && mkdir -p /app/data /home/app/.cache \
    && chown -R 10001:10001 /app /home/app/.cache

WORKDIR /app

COPY --from=builder /install/ /usr/local/
COPY --from=builder --chown=10001:10001 /build/agents/ /app/agents/

ENV ADK_SESSION_DB_URL=sqlite+aiosqlite:////app/data/agent_sessions.db \
    SUPPORT_FEEDBACK_LOG=/app/data/support_feedback.jsonl \
    SUPPORT_TICKET_LOG=/app/data/support_tickets.jsonl

USER 10001:10001
EXPOSE 8002

HEALTHCHECK --interval=30s --timeout=5s --start-period=45s --retries=3 \
    CMD python -c "import json; from urllib.request import urlopen; assert json.load(urlopen('http://127.0.0.1:8002/health', timeout=3))['ready']" || exit 1

CMD ["uvicorn", "services.agent_service.main:app", "--host", "0.0.0.0", "--port", "8002"]
