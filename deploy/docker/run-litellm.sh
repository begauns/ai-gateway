#!/usr/bin/env bash
set -euo pipefail
if [ -f /app/.secrets/litellm.env ]; then
  set -a
  . /app/.secrets/litellm.env
  set +a
fi
exec litellm --config /app/config/providers.yaml --host 127.0.0.1 --port 4001
