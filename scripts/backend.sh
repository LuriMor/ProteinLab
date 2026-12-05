#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec .venv/bin/uvicorn proteinlab.backend.app:create_app --factory --host 127.0.0.1 --port "${PROTEINLAB_API_PORT:-8000}" "$@"
