#!/usr/bin/env bash
# Run the full MTMC pipeline on-device and show the result -- NOT a replay of an
# old results/overlay.mp4, every step below actually re-runs. Runs unchanged on
# a CPU box or a Jetson.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
PY="$REPO_ROOT/.venv/bin/python"

STRIDE=25
OVERLAY_OUT="results/overlay.mp4"
RECORD_PATH="$OVERLAY_OUT"
DO_RECORD=0
OPEN_VIEWER=1

while [ $# -gt 0 ]; do
    case "$1" in
        --record)
            DO_RECORD=1
            if [ $# -ge 2 ] && [[ "$2" != --* ]]; then
                RECORD_PATH="$2"
                shift
            fi
            shift
            ;;
        --record=*)
            DO_RECORD=1
            RECORD_PATH="${1#--record=}"
            shift
            ;;
        --no-open)
            OPEN_VIEWER=0
            shift
            ;;
        --stride)
            STRIDE="$2"
            shift 2
            ;;
        --stride=*)
            STRIDE="${1#--stride=}"
            shift
            ;;
        *)
            echo "unknown argument: $1" >&2
            echo "usage: $0 [--record[=PATH]] [--no-open] [--stride N]" >&2
            exit 1
            ;;
    esac
done

if [ -z "${DISPLAY:-}" ] && [ "$OPEN_VIEWER" = "1" ]; then
    echo "-- no \$DISPLAY detected (headless) -- will skip opening a viewer and just print the path"
    OPEN_VIEWER=0
fi

echo "=== MTMC full pipeline (stride=$STRIDE) ==="

echo "--- 1/7 extract_frames ---"
"$PY" -m src.prep.extract_frames --stride "$STRIDE"

echo "--- 2/7 make_tracklets_epfl ---"
"$PY" -m src.prep.make_tracklets_epfl --stride "$STRIDE"

echo "--- 3/7 extract_embeddings ---"
"$PY" -m src.prep.extract_embeddings

echo "--- 4/7 derive_topology ---"
"$PY" -m src.prep.derive_topology

echo "--- 5/7 associate ---"
"$PY" -m src.engine.associate

echo "--- 6/7 run_ablation ---"
"$PY" -m src.eval.run_ablation

echo "--- 7/7 render_overlay ---"
"$PY" -m src.eval.render_overlay --out "$OVERLAY_OUT"

if [ "$DO_RECORD" = "1" ] && [ "$RECORD_PATH" != "$OVERLAY_OUT" ]; then
    mkdir -p "$(dirname "$RECORD_PATH")"
    cp "$OVERLAY_OUT" "$RECORD_PATH"
    echo "-- recorded copy -> $RECORD_PATH"
fi

echo "=== pipeline complete ==="

if [ "$OPEN_VIEWER" = "1" ]; then
    if command -v xdg-open >/dev/null 2>&1; then
        echo "-- opening $OVERLAY_OUT"
        xdg-open "$OVERLAY_OUT" >/dev/null 2>&1 &
    else
        echo "-- xdg-open not found; overlay saved at: $REPO_ROOT/$OVERLAY_OUT"
    fi
else
    echo "overlay saved at: $REPO_ROOT/$OVERLAY_OUT"
fi
