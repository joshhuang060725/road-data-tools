#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
DATA_ROOT="${ROAD_DATA_ROOT:-/Volumes/Josh_T7/Datalist/dataset1116_finish}"
PYTHON="$(command -v python3.12 || command -v python3)"
cd "$ROOT"
exec "$PYTHON" run_viewer.py --root "$DATA_ROOT" --host 127.0.0.1 --port 8766 --open-browser
