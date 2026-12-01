#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export LEROBOT_ANNOTATE_CACHE="$PROJECT_ROOT/output/lerobot_annotate/cache"
export LEROBOT_ANNOTATE_EXPORT="$PROJECT_ROOT/output/lerobot_annotate/exports"
# Avoid inheriting ROS Python packages from the acquisition shell.
unset PYTHONPATH PYTHONHOME
cd "$PROJECT_ROOT/third_party/lerobot-annotate"
exec "$PROJECT_ROOT/.venv-lerobot-annotate/bin/python" -m uvicorn backend.app:app --host 127.0.0.1 --port "${PORT:-7860}"
