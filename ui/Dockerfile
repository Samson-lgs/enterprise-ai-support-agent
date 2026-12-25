FROM python:3.12-slim AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

COPY pyproject.toml ./

RUN python -c "import tomllib; project = tomllib.load(open('pyproject.toml', 'rb')); open('/tmp/ui-requirements.txt', 'w').write('\n'.join(project['project']['optional-dependencies']['ui']))" \
    && python -m pip wheel --no-cache-dir --wheel-dir=/wheels \
        --requirement=/tmp/ui-requirements.txt \
    && python -m pip install --no-cache-dir --no-index --find-links=/wheels \
        --prefix=/install --requirement=/tmp/ui-requirements.txt

FROM python:3.12-slim AS runtime

ENV HOME=/tmp \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --create-home \
        --home-dir /home/app --shell /usr/sbin/nologin app \
    && mkdir -p /app \
    && chown 10001:10001 /app

WORKDIR /app

COPY --from=builder /install/ /usr/local/
COPY --chown=10001:10001 ui/app.py ui/pdf_upload.py ./
COPY --chown=10001:10001 services/access.py services/reports.py ./services/

USER 10001:10001
EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "from urllib.request import urlopen; assert urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3).status == 200" || exit 1

CMD ["streamlit", "run", "app.py"]

