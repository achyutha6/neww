#!/usr/bin/env bash
# Container entrypoint: FastAPI in the background, Streamlit in the foreground.
# PORT (public, default 7860) serves the UI; API_PORT (default 8000) serves the API.
set -euo pipefail
cd "$(dirname "$0")/.."

PORT="${PORT:-7860}"
API_PORT="${API_PORT:-8000}"

uvicorn hbu.app.api:app --host 0.0.0.0 --port "$API_PORT" --log-level warning &
API_PID=$!
trap 'kill $API_PID 2>/dev/null || true' EXIT

exec streamlit run src/hbu/app/ui.py \
    --server.port "$PORT" --server.address 0.0.0.0 \
    --server.headless true --server.maxUploadSize 200 \
    --server.enableXsrfProtection false --browser.gatherUsageStats false
