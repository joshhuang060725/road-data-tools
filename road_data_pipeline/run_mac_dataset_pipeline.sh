#!/bin/bash
# macOS entry point; the stages live in run_pipeline.py (also used by the viewer's Tasks page
# and on Windows with --device cuda). Extra arguments are passed through, e.g.
#   ./run_mac_dataset_pipeline.sh --stages build,heading --packages <pkg>
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
SOURCE="/Volumes/Josh_T7/Datalist/dataset1116"
OUTPUT="/Volumes/Josh_T7/Datalist/dataset1116_finish"
PY="$ROOT/.venv/bin/python"
export ROAD_MODEL_DIR="$ROOT/models"
export ROAD_POSE_PROJECT="$ROOT/pose_project"

if [[ ! -x "$PY" ]]; then echo "Missing project virtualenv: $PY" >&2; exit 2; fi

# audit -> links -> build (MPS, 3 workers) -> heading -> check -> tracks -> world
exec "$PY" "$ROOT/run_pipeline.py" --source "$SOURCE" --output "$OUTPUT" --device mps --workers 3 --threads 2 "$@"
