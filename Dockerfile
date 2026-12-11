FROM python:3.13-slim

ARG UID=1000
ARG GID=1000

LABEL org.opencontainers.image.source="https://github.com/begauns/ai-gateway" \
      org.opencontainers.image.title="ai-gateway" \
      org.opencontainers.image.description="AI Gateway: auth/scopes, model proxy and OpenCode agent adapter"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/tmp \
    XDG_CACHE_HOME=/tmp/.cache

WORKDIR /app

RUN groupadd --gid "${GID}" app 2>/dev/null || true \
 && useradd --uid "${UID}" --gid "${GID}" --create-home --home-dir /home/app --shell /usr/sbin/nologin app \
 && mkdir -p /home/app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt supervisor==4.2.5 setuptools==80.9.0

COPY app ./app
COPY config ./config
COPY deploy/docker ./deploy/docker
COPY README.md ./

RUN chmod +x /app/deploy/docker/*.sh \
 && mkdir -p /app/data /app/logs /app/.secrets \
 && chown -R app:app /app /home/app

USER app
EXPOSE 8010

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8010/health', timeout=3)"

ENTRYPOINT ["/app/deploy/docker/entrypoint.sh"]
