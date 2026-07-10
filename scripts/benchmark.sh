#!/usr/bin/env bash
# On-device embedding-extraction benchmark across available precisions
# (cpu: fp32 only; cuda: fp32 and fp16) -> results/benchmark_<device>.csv.
# Runs unchanged on a CPU box or a Jetson.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
PY="$REPO_ROOT/.venv/bin/python"

mkdir -p results

TMPDIR_LOCAL="$(mktemp -d)"
trap 'rm -rf "$TMPDIR_LOCAL"' EXIT

# Small helper scripts written as files (not `python -c '...'`) to avoid shell-quoting
# fragility around the nested JSON/f-string quotes below.
DEVICE_REPORT_SCRIPT="$TMPDIR_LOCAL/device_report.py"
cat > "$DEVICE_REPORT_SCRIPT" <<'PYEOF'
import json, sys
sys.path.insert(0, ".")
from src.utils.device import device_report
print(json.dumps(device_report()))
PYEOF

FIELD_SCRIPT="$TMPDIR_LOCAL/field.py"
cat > "$FIELD_SCRIPT" <<'PYEOF'
import json, sys
print(json.loads(sys.argv[1])[sys.argv[2]])
PYEOF

ROW_SCRIPT="$TMPDIR_LOCAL/row.py"
cat > "$ROW_SCRIPT" <<'PYEOF'
import json, sys
d = json.loads(sys.stdin.read())
mem = d["peak_gpu_mem_mb"]
mem_str = f"{mem:.1f}" if mem is not None else ""
print(f"{d['device']},{d['precision']},{d['ms_per_crop']:.3f},{d['crops_per_sec']:.2f},{mem_str}")
PYEOF

DEVICE_JSON="$("$PY" "$DEVICE_REPORT_SCRIPT")"
echo "device report: $DEVICE_JSON"
DEVICE_TYPE="$("$PY" "$FIELD_SCRIPT" "$DEVICE_JSON" device)"

CSV="results/benchmark_${DEVICE_TYPE}.csv"
echo "device,precision,ms_per_crop,crops_per_sec,peak_gpu_mem_mb" > "$CSV"

DUMMY_OUT="$TMPDIR_LOCAL/bench_tracklets.json"

run_one () {
    local dtype="$1"
    echo "--- benchmarking dtype=$dtype ---"
    local log="$TMPDIR_LOCAL/log_$dtype.txt"
    "$PY" -m src.prep.extract_embeddings --benchmark --dtype "$dtype" --out "$DUMMY_OUT" | tee "$log"
    grep '^BENCHMARK_JSON:' "$log" | sed 's/^BENCHMARK_JSON://' | "$PY" "$ROW_SCRIPT" >> "$CSV"
}

if [ "$DEVICE_TYPE" = "cuda" ]; then
    run_one fp32
    run_one fp16
else
    run_one fp32
fi

echo ""
echo "=== benchmark results ($CSV) ==="
column -t -s, "$CSV" 2>/dev/null || cat "$CSV"
echo ""
echo "device_report: $DEVICE_JSON"
