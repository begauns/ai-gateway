#!/bin/sh
# Idempotent first-start bootstrap for config and secrets.
# Runs as root in the init container; never overwrites existing files.
set -eu

PUID="${PUID:-1000}"
PGID="${PGID:-1000}"
ADMIN_PASSWORD="${ADMIN_PASSWORD:-admin}"

mkdir -p /config /secrets /data /logs

# Seed config only if missing.
for f in gateway.yaml gateway.docker.yaml providers.yaml providers.settings.yaml; do
  if [ ! -e "/config/$f" ] && [ -e "/app/config/$f" ]; then
    cp "/app/config/$f" "/config/$f"
  fi
done

master=""
if [ -f /secrets/gateway.env ]; then
  master="$(sed -n 's/^LITELLM_MASTER_KEY=//p' /secrets/gateway.env | head -n1 | tr -d "'" | tr -d '"')"
fi
if [ -z "$master" ] && [ -f /secrets/litellm.env ]; then
  master="$(sed -n 's/^LITELLM_MASTER_KEY=//p' /secrets/litellm.env | head -n1 | tr -d "'" | tr -d '"')"
fi
if [ -z "$master" ]; then
  master="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
fi

session=""
if [ -f /secrets/gateway.env ]; then
  session="$(sed -n 's/^ADMIN_SESSION_SECRET=//p' /secrets/gateway.env | head -n1 | tr -d "'" | tr -d '"')"
fi
if [ -z "$session" ]; then
  session="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
fi

if [ ! -f /secrets/gateway.env ]; then
  {
    printf 'LITELLM_MASTER_KEY=%s\n' "$master"
    printf 'ADMIN_SESSION_SECRET=%s\n' "$session"
    printf 'ADMIN_SESSION_TTL=43200\n'
    printf 'ADMIN_PASSWORD=%s\n' "$ADMIN_PASSWORD"
    printf 'AI_GATEWAY_HOST=0.0.0.0\n'
    printf 'AI_GATEWAY_PORT=8010\n'
    printf 'AI_GATEWAY_CONFIG=/app/config/gateway.docker.yaml\n'
    printf 'AI_GATEWAY_CLIENTS=/app/.secrets/clients.yaml\n'
    printf 'AI_GATEWAY_TOKENS=/app/.secrets/tokens.json\n'
    printf 'AI_GATEWAY_DATA=/app/data/conversations.json\n'
    printf 'AI_GATEWAY_AUDIT=/app/logs/audit.jsonl\n'
    printf 'AI_GATEWAY_LITELLM_ENV=/app/.secrets/litellm.env\n'
    printf 'AI_GATEWAY_ENV=/app/.secrets/gateway.env\n'
    printf 'AI_GATEWAY_PROVIDER_SETTINGS=/app/config/providers.settings.yaml\n'
    printf 'LIST_EMBEDDINGS=false\n'
  } > /secrets/gateway.env
else
  if ! grep -q '^LITELLM_MASTER_KEY=' /secrets/gateway.env; then
    printf 'LITELLM_MASTER_KEY=%s\n' "$master" >> /secrets/gateway.env
  fi
  if ! grep -q '^ADMIN_SESSION_SECRET=' /secrets/gateway.env; then
    printf 'ADMIN_SESSION_SECRET=%s\n' "$session" >> /secrets/gateway.env
  fi
fi

if [ ! -f /secrets/litellm.env ]; then
  {
    printf 'LITELLM_MASTER_KEY=%s\n' "$master"
    printf 'LITELLM_LOG=INFO\n'
    printf 'LITELLM_TELEMETRY_DISABLED=True\n'
  } > /secrets/litellm.env
else
  if ! grep -q '^LITELLM_MASTER_KEY=' /secrets/litellm.env; then
    printf 'LITELLM_MASTER_KEY=%s\n' "$master" >> /secrets/litellm.env
  fi
fi

if [ ! -f /secrets/clients.yaml ]; then
  printf 'clients: []\n' > /secrets/clients.yaml
fi
if [ ! -f /secrets/admin-password.txt ]; then
  printf '%s\n' "$ADMIN_PASSWORD" > /secrets/admin-password.txt
fi

# Warn if master keys differ (do not overwrite user data).
gw_master="$(sed -n 's/^LITELLM_MASTER_KEY=//p' /secrets/gateway.env | head -n1 | tr -d "'" | tr -d '"')"
ll_master="$(sed -n 's/^LITELLM_MASTER_KEY=//p' /secrets/litellm.env | head -n1 | tr -d "'" | tr -d '"')"
if [ -n "$gw_master" ] && [ -n "$ll_master" ] && [ "$gw_master" != "$ll_master" ]; then
  echo "bootstrap: WARNING: LITELLM_MASTER_KEY differs between gateway.env and litellm.env" >&2
fi

chown -R "$PUID:$PGID" /config /secrets /data /logs
chmod 700 /secrets /data /logs
find /secrets -maxdepth 1 -type f -exec chmod 600 {} +
find /config -maxdepth 1 -type f -exec chmod 644 {} +

echo "bootstrap: config and secrets ready; change the admin password immediately"
