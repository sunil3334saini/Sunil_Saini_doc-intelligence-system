#!/usr/bin/env bash
# Convenience launcher (macOS/Linux). See README for the manual steps.
set -e
cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

pip install -q -r requirements.txt
# Recommended for accuracy (comment out to skip the heavier install):
pip install -q -r requirements-embeddings.txt || echo "note: local embeddings not installed; using hashing fallback"

exec uvicorn backend.main:app --host 0.0.0.0 --port 8000
