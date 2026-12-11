#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; . ./.secrets/gateway.env; set +a
exec ./.venv/bin/uvicorn app.main:create_app --factory \
  --host "${AI_GATEWAY_HOST:-127.0.0.1}" --port "${AI_GATEWAY_PORT:-8040}"
