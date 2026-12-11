#!/usr/bin/env bash
set -euo pipefail
OWNER="${GHCR_OWNER:?set GHCR_OWNER}"
IMAGE="ghcr.io/${OWNER}/ai-gateway"
cd "$(dirname "$0")/.."
TAG="${GIT_SHA:-$(git rev-parse --short=12 HEAD 2>/dev/null || date +%Y%m%d%H%M%S)}"
docker build --platform linux/amd64 \
  -t "${IMAGE}:latest" \
  -t "${IMAGE}:sha-${TAG}" .
docker push "${IMAGE}:latest"
docker push "${IMAGE}:sha-${TAG}"
echo "pushed ${IMAGE}:latest and ${IMAGE}:sha-${TAG}"
