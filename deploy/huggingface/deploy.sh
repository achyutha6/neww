#!/usr/bin/env bash
# Usage: HF_TOKEN=hf_xxx ./deploy/huggingface/deploy.sh <username>/hbu-tea-assistant [--private]
set -euo pipefail
: "${HF_TOKEN:?Set HF_TOKEN to a Hugging Face write token}"
SPACE="${1:?Give the space id, e.g. myname/hbu-tea-assistant}"
shift || true
cd "$(dirname "$0")/../.."
python -m pip install --quiet huggingface_hub
python deploy/huggingface/deploy.py --space "$SPACE" "$@"
