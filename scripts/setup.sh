#!/usr/bin/env bash
# Resilient, idempotent, Jetson-aware one-time setup.
#
# Deliberately does NOT use `set -e`: every install step is individually
# guarded (if/else around each `pip install`) so one failure -- a missing
# Jetson wheel, a flaky network, an unbuildable package -- never aborts the
# rest of setup. Re-running is always safe and cheap: every step is
# skip-if-already-present or retry-if-still-missing. The only thing that
# hard-fails the script is being unable to create the venv at all; every
# other gap is reported at the end and left for a re-run.
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "=== MTMC setup ==="
echo "repo root: $REPO_ROOT"

# --- platform detection (mirrors src/utils/device.py's is_jetson()) ---
IS_JETSON=false
if [ -f /proc/device-tree/model ] && grep -qi "jetson\|tegra" /proc/device-tree/model 2>/dev/null; then
    IS_JETSON=true
elif [ -f /etc/nv_tegra_release ]; then
    IS_JETSON=true
fi
echo "platform: $([ "$IS_JETSON" = true ] && echo Jetson || echo generic)"

# --- status tracking (parallel arrays: name | required | state | note) ---
STATUS_NAMES=()
STATUS_REQUIRED=()
STATUS_STATES=()
STATUS_NOTES=()

record () {
    STATUS_NAMES+=("$1")
    STATUS_REQUIRED+=("$2")
    STATUS_STATES+=("$3")
    STATUS_NOTES+=("$4")
}

# --- 1. venv (hard prerequisite -- only thing allowed to abort the script) ---
VENV_OK=true
if [ ! -d ".venv" ]; then
    if [ "$IS_JETSON" = true ]; then
        echo "-- creating .venv --system-site-packages (Jetson: so it can see JetPack's system torch/opencv)"
        if ! python3 -m venv --system-site-packages .venv; then
            VENV_OK=false
        fi
    else
        echo "-- creating .venv"
        if ! python3 -m venv .venv; then
            VENV_OK=false
        fi
    fi
else
    echo "-- .venv already exists, skipping creation"
fi

if [ "$VENV_OK" = false ]; then
    echo "FATAL: could not create .venv -- cannot continue." >&2
    exit 1
fi

# shellcheck disable=SC1091
source .venv/bin/activate
if [ -z "${VIRTUAL_ENV:-}" ]; then
    echo "FATAL: venv activation did not set \$VIRTUAL_ENV -- cannot continue." >&2
    exit 1
fi
echo "-- venv active: $VIRTUAL_ENV"

PY="$VIRTUAL_ENV/bin/python"
PIP="$VIRTUAL_ENV/bin/pip"

if [ "$IS_JETSON" = true ]; then
    cat <<'EOF'

NOTE (Jetson): torch, torchvision, and opencv must come from NVIDIA JetPack/L4T
wheels or the NGC container -- plain `pip install torch` does NOT give you a
CUDA-enabled build here, and torch.cuda.is_available() would silently be
False. This script NEVER pip-installs torch/torchvision on Jetson: it uses
--system-site-packages so JetPack's system Python packages are visible in
.venv, and otherwise installs local wheels from $JETSON_WHEELS (default
./jetson_wheels/) if you've placed any there. See CLAUDE.md's "Device &
platform compatibility" section.

EOF
fi

# --- helpers ---

import_name_for () {
    case "$1" in
        opencv-python) echo "cv2" ;;
        Pillow) echo "PIL" ;;
        cython|Cython) echo "Cython" ;;
        *) echo "$1" ;;
    esac
}

already_importable () {
    "$PY" -c "import $1" >/dev/null 2>&1
}

imported_version () {
    "$PY" -c "import $1; print(getattr($1, '__version__', '?'))" 2>/dev/null || echo "?"
}

# Generic package: skip if already importable; else pip install pinned, falling
# back to unpinned on failure; never aborts, always records a status.
install_generic () {
    local pipname="$1" specline="$2"
    local impname; impname="$(import_name_for "$pipname")"

    if already_importable "$impname"; then
        record "$pipname" "$specline" "PRESENT" "already importable (v$(imported_version "$impname"))"
        return
    fi

    echo "-- installing $specline"
    local log; log="$(mktemp)"
    if "$PIP" install "$specline" >"$log" 2>&1; then
        record "$pipname" "$specline" "INSTALLED" "pinned"
        rm -f "$log"
        return
    fi

    echo "   pinned install of '$specline' failed, retrying unpinned '$pipname'"
    if "$PIP" install "$pipname" >"$log" 2>&1; then
        record "$pipname" "$specline" "INSTALLED" "unpinned (pinned attempt failed)"
        rm -f "$log"
        return
    fi

    local reason; reason="$(grep -m1 -E "ERROR|error:" "$log" | head -c 120)"
    [ -z "$reason" ] && reason="pip install failed (see $log)"
    record "$pipname" "$specline" "FAILED" "$reason"
    rm -f "$log"
}

# torch / torchvision: NEVER pip-install from PyPI. Already importable (incl.
# via --system-site-packages on Jetson) -> PRESENT. On Jetson without that,
# install a local wheel from $JETSON_WHEELS if one's been placed there, else
# SKIPPED (must be provided via JetPack, not this script). On non-Jetson,
# pip-install normally (generic PyPI wheels are fine there).
handle_torch_family () {
    local pipname="$1" specline="$2"

    if already_importable "$pipname"; then
        record "$pipname" "$specline" "PRESENT" "already importable (v$(imported_version "$pipname"))"
        return
    fi

    if [ "$IS_JETSON" = true ]; then
        local wheel_dir="${JETSON_WHEELS:-./jetson_wheels/}"
        local wheel
        wheel="$(ls "$wheel_dir"/"${pipname}"*.whl 2>/dev/null | head -1)"
        if [ -n "$wheel" ]; then
            echo "-- installing $pipname from local Jetson wheel: $wheel"
            if "$PIP" install "$wheel" >/dev/null 2>&1; then
                record "$pipname" "$specline" "INSTALLED" "from local wheel $wheel"
            else
                record "$pipname" "$specline" "FAILED" "local wheel install failed: $wheel"
            fi
        else
            record "$pipname" "$specline" "SKIPPED" \
                "Jetson: not importable and no wheel in $wheel_dir -- install via JetPack, never pip"
        fi
        return
    fi

    echo "-- installing $specline"
    local log; log="$(mktemp)"
    if "$PIP" install "$specline" >"$log" 2>&1; then
        record "$pipname" "$specline" "INSTALLED" "pinned"
    else
        echo "   pinned install of '$specline' failed, retrying unpinned '$pipname'"
        if "$PIP" install "$pipname" >"$log" 2>&1; then
            record "$pipname" "$specline" "INSTALLED" "unpinned (pinned attempt failed)"
        else
            local reason; reason="$(grep -m1 -E "ERROR|error:" "$log" | head -c 120)"
            [ -z "$reason" ] && reason="pip install failed (see $log)"
            record "$pipname" "$specline" "FAILED" "$reason"
        fi
    fi
    rm -f "$log"
}

# --- 2. dependencies, one at a time (package list mirrors requirements.txt) ---
echo ""
echo "=== installing dependencies (one at a time, resilient) ==="

install_generic "numpy" "numpy>=1.24"
install_generic "opencv-python" "opencv-python>=4.8"   # SKIPPED entirely if `import cv2`
                                                         # already works (e.g. JetPack-provided)
install_generic "Pillow" "Pillow>=10.0"
install_generic "scipy" "scipy>=1.11"

handle_torch_family "torch" "torch>=2.0"
handle_torch_family "torchvision" "torchvision>=0.15"

# cython<3 + tensorboard MUST be importable before torchreid is attempted --
# its setup.py imports the torchreid package itself, which needs numpy/scipy
# already importable, and separately needs tensorboard for a build-time import
# in torchreid/engine/engine.py that upstream doesn't declare as a dependency.
install_generic "cython" "cython<3"
install_generic "tensorboard" "tensorboard"
install_generic "gdown" "gdown>=5.0"

install_generic "motmetrics" "motmetrics>=1.4"
install_generic "matplotlib" "matplotlib>=3.7"
install_generic "pytest" "pytest>=8.0"

# torchreid: installed LAST, only once numpy is importable, with
# --no-build-isolation so its setup.py builds against this venv (which now has
# numpy/scipy/cython/tensorboard) instead of an empty isolated PEP517 build env.
echo "-- torchreid (from source, after numpy/cython/tensorboard)"
if already_importable "torchreid"; then
    record "torchreid" "git+deep-person-reid" "PRESENT" "already importable (v$(imported_version torchreid))"
elif ! already_importable "numpy"; then
    record "torchreid" "git+deep-person-reid" "SKIPPED" "numpy not importable, cannot build torchreid"
else
    log="$(mktemp)"
    if "$PIP" install --no-build-isolation \
        "git+https://github.com/KaiyangZhou/deep-person-reid.git" >"$log" 2>&1; then
        record "torchreid" "git+deep-person-reid" "INSTALLED" "from source, --no-build-isolation"
    else
        reason="$(grep -m1 -E "ERROR|error:" "$log" | head -c 120)"
        [ -z "$reason" ] && reason="pip install failed (see $log)"
        record "torchreid" "git+deep-person-reid" "FAILED" "$reason"
    fi
    rm -f "$log"
fi

# --- 3. dataset (see DATA.md) -- non-fatal per file ---
echo ""
echo "=== dataset ==="
fetch () {
    local url="$1" out="$2"
    if curl -fL --max-time 120 -o "$out" "$url"; then
        echo "   OK   $out"
    else
        echo "   WARN: failed to download $url -> $out (see DATA.md to fetch manually)" >&2
        rm -f "$out"
    fi
}
if [ ! -d "data" ] || [ -z "$(ls -A data 2>/dev/null)" ]; then
    echo "-- data/ missing or empty, fetching dataset"
    mkdir -p data/video data/calib data/gt
    fetch https://documents.epfl.ch/groups/c/cv/cvlab-pom-video1/www/6p-c0.avi data/video/6p-c0.avi
    fetch https://documents.epfl.ch/groups/c/cv/cvlab-pom-video1/www/6p-c1.avi data/video/6p-c1.avi
    fetch https://documents.epfl.ch/groups/c/cv/cvlab-pom-video1/www/6p-c2.avi data/video/6p-c2.avi
    fetch https://documents.epfl.ch/groups/c/cv/cvlab-pom-video1/www/6p-c3.avi data/video/6p-c3.avi
    fetch https://www.epfl.ch/labs/cvlab/wp-content/uploads/2018/08/calibration-6p.txt data/calib/calibration-6p.txt
    fetch https://www.epfl.ch/labs/cvlab/wp-content/uploads/2018/08/gt_lab_6p.txt data/gt/gt_lab_6p.txt
else
    echo "-- data/ already present, skipping dataset download"
fi

# --- 4. ReID weights -- non-fatal ---
echo ""
echo "=== ReID weights ==="
WEIGHTS="weights/osnet_x1_0_market1501.pth"
if [ ! -f "$WEIGHTS" ]; then
    mkdir -p weights
    if already_importable "gdown"; then
        echo "-- fetching OSNet Market1501 weights -> $WEIGHTS"
        if ! "$PY" -c "import gdown; gdown.download(id='1vduhq5DpN2q1g4fYEZfPI17MJeh9qyrA', output='$WEIGHTS', quiet=False)"; then
            echo "   WARN: weight download failed -- re-run ./scripts/setup.sh, or fetch manually (see CLAUDE.md)" >&2
        fi
    else
        echo "   WARN: gdown not importable, cannot fetch weights automatically -- re-run ./scripts/setup.sh later" >&2
    fi
else
    echo "-- $WEIGHTS already present, skipping"
fi

# --- 5. report ---
echo ""
echo "=== dependency report ==="
printf "%-14s %-24s %-10s %s\n" "package" "required" "status" "note"
printf "%-14s %-24s %-10s %s\n" "-------" "--------" "------" "----"
n_ok=0
n_missing=0
for i in "${!STATUS_NAMES[@]}"; do
    printf "%-14s %-24s %-10s %s\n" "${STATUS_NAMES[$i]}" "${STATUS_REQUIRED[$i]}" "${STATUS_STATES[$i]}" "${STATUS_NOTES[$i]}"
    case "${STATUS_STATES[$i]}" in
        INSTALLED|PRESENT) n_ok=$((n_ok + 1)) ;;
        *) n_missing=$((n_missing + 1)) ;;
    esac
done
echo ""
if [ "$n_missing" -eq 0 ]; then
    echo "$n_ok ok, $n_missing missing -- all dependencies satisfied."
else
    echo "$n_ok ok, $n_missing missing -- re-run ./scripts/setup.sh after providing the missing items."
fi

echo ""
echo "=== device check ==="
if ! "$PY" src/utils/device.py; then
    echo "WARN: device check failed (see dependency report above, likely torch)" >&2
fi

echo ""
echo "=== setup complete ==="
echo "next: ./scripts/run.sh"
exit 0
