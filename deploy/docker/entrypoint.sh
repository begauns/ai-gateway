#!/usr/bin/env bash
set -euo pipefail
mkdir -p /app/data /app/logs
exec supervisord -c /app/deploy/docker/supervisord.conf
