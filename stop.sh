#!/usr/bin/env bash
set -euo pipefail
NAME="${NAME:-nemochonk-vllm}"
docker stop -t "${STOP_TIMEOUT:-30}" "$NAME" >/dev/null 2>&1 || true
docker rm -f "$NAME" >/dev/null 2>&1 || true
echo "stopped/removed $NAME"
