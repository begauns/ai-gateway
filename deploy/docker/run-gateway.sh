#!/usr/bin/env bash
set -euo pipefail
if [ -f /app/.secrets/gateway.env ]; then
  set -a
  . /app/.secrets/gateway.env
  set +a
fi
export AI_GATEWAY_CONFIG=/app/config/gateway.docker.yaml
export AI_GATEWAY_CLIENTS=/app/.secrets/clients.yaml
export AI_GATEWAY_TOKENS=/app/.secrets/tokens.json
export AI_GATEWAY_DATA=/app/data/conversations.json
export AI_GATEWAY_AUDIT=/app/logs/audit.jsonl
export AI_GATEWAY_LITELLM_ENV=/app/.secrets/litellm.env
export AI_GATEWAY_ENV=/app/.secrets/gateway.env
export AI_GATEWAY_PROVIDER_SETTINGS=/app/config/providers.settings.yaml
exec uvicorn app.main:create_app --factory \
  --host "${AI_GATEWAY_HOST:-0.0.0.0}" --port "${AI_GATEWAY_PORT:-8010}"
