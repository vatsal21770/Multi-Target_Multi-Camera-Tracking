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
#
# The venv is ALWAYS self-contained (plain `python3 -m venv .venv`, no
# --system-site-packages), on every platform including Jetson. An earlier
# version of this script used --system-site-packages on Jetson to expose
# JetPack's system torch/opencv -- but that also exposes the SYSTEM's
# pyOpenSSL/cryptography, which on JetPack images is routinely a mismatched
# pair (system OpenSSL vs. what the venv's pip/urllib3 expect), and it
# breaks pip's own HTTPS calls inside the venv. A self-contained venv fed by
# local wheels (see $JETSON_WHEELS below) avoids that class of breakage
# entirely, at the cost of requiring those wheels to be provided up front.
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

JETSON_WHEELS="${JETSON_WHEELS:-./jetson_wheels/}"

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
# Always plain, self-contained -- see the rationale comment at the top of this file.
VENV_OK=true
if [ ! -d ".venv" ]; then
    echo "-- creating .venv (self-contained, no --system-site-packages)"
    if ! python3 -m venv .venv; then
        VENV_OK=false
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
    cat <<EOF

NOTE (Jetson): torch and torchvision are NEVER pip-installed from PyPI here --
generic PyPI wheels aren't built for Jetson's ARM64+CUDA target, and
torch.cuda.is_available() would silently be False even if the install
"succeeds". This venv is self-contained (no --system-site-packages, see the
comment at the top of this script for why), so those two packages come ONLY
from local wheel files you provide in \$JETSON_WHEELS (default
./jetson_wheels/, currently: $JETSON_WHEELS) -- typically obtained from
NVIDIA's JetPack/L4T wheel index or built in the NGC container and copied
over. If no matching wheel is found there, torch/torchvision are reported
FAILED below, not silently skipped. See CLAUDE.md's "Device & platform
compatibility" section.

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

# Wheel filenames follow PEP 427: the distribution name has "-" normalized to
# "_" (e.g. opencv-python -> opencv_python-4.8.0-...whl). Case-insensitive
# match since older wheels sometimes keep the original casing (Pillow-...).
#
# CAVEAT (found in testing): wheel installs use --no-deps, so a package's own
# transitive dependencies are NOT pulled in unless THEY also have a matching
# wheel in $JETSON_WHEELS (or already importable another way). A package
# "installed" this way with an unmet dependency will still fail its own
# import check (`already_importable`), which is at least honest -- it won't
# be misreported as PRESENT -- but it WILL be re-attempted (and re-"succeed"
# at the pip step, then fail to import) on every re-run rather than settling
# into a working PRESENT state. Whoever populates $JETSON_WHEELS for a fully
# offline install needs to include the full transitive dependency set, not
# just the top-level packages.
find_wheel () {
    local pipname="$1"
    local prefix="${pipname//-/_}"
    find "$JETSON_WHEELS" -maxdepth 1 -iname "${prefix}*.whl" 2>/dev/null | sort | head -1
}

# Generic package, applied per dependency in this order:
#   (a) already importable in the venv -> PRESENT, skip
#   (b) a matching wheel in $JETSON_WHEELS -> `pip install --no-deps <wheel>`
#       (local, no network, no SSL path -- see top-of-file rationale)
#   (c) else pip install from PyPI/index, pinned then unpinned on failure
# Never aborts; always records a status.
install_package () {
    local pipname="$1" specline="$2"
    local impname; impname="$(import_name_for "$pipname")"

    if already_importable "$impname"; then
        record "$pipname" "$specline" "PRESENT" "already importable (v$(imported_version "$impname"))"
        return
    fi

    local wheel; wheel="$(find_wheel "$pipname")"
    if [ -n "$wheel" ]; then
        echo "-- installing $pipname from local wheel: $wheel"
        if "$PIP" install --no-deps "$wheel" >/dev/null 2>&1 && already_importable "$impname"; then
            record "$pipname" "$specline" "INSTALLED(wheel)" "$wheel"
            return
        fi
        # --no-deps can leave a package that "installed" but doesn't actually
        # import (missing transitive deps, see caveat above). Don't leave that
        # half-installed remnant sitting in site-packages -- it can silently
        # break unrelated later steps that happen to import it (this exact
        # thing was observed: an incomplete gdown broke torchreid's own
        # setup.py, which imports gdown internally). Roll back and fall
        # through to a real pip install instead.
        echo "   wheel install for $wheel did not result in an importable package -- rolling back, falling back to pip index"
        "$PIP" uninstall -y "$pipname" >/dev/null 2>&1 || true
    fi

    echo "-- installing $specline (pip index)"
    local log; log="$(mktemp)"
    if "$PIP" install "$specline" >"$log" 2>&1; then
        record "$pipname" "$specline" "INSTALLED(pip)" "pinned"
        rm -f "$log"
        return
    fi

    echo "   pinned install of '$specline' failed, retrying unpinned '$pipname'"
    if "$PIP" install "$pipname" >"$log" 2>&1; then
        record "$pipname" "$specline" "INSTALLED(pip)" "unpinned (pinned attempt failed)"
        rm -f "$log"
        return
    fi

    local reason; reason="$(grep -m1 -E "ERROR|error:" "$log" | head -c 120)"
    [ -z "$reason" ] && reason="pip install failed (see $log)"
    record "$pipname" "$specline" "FAILED" "$reason"
    rm -f "$log"
}

# torch / torchvision: same (a)/(b) as install_package, but step (c) differs --
# on Jetson there IS no valid (c): a PyPI/index install would silently give a
# non-CUDA, wrong-arch build, which is worse than failing loudly. So on Jetson,
# no wheel found -> FAILED (not SKIPPED -- this is a real, actionable gap, not
# something to quietly ignore). On non-Jetson, PyPI wheels are fine, so (c)
# proceeds normally.
handle_torch_family () {
    local pipname="$1" specline="$2"

    if already_importable "$pipname"; then
        record "$pipname" "$specline" "PRESENT" "already importable (v$(imported_version "$pipname"))"
        return
    fi

    local wheel; wheel="$(find_wheel "$pipname")"
    if [ -n "$wheel" ]; then
        echo "-- installing $pipname from local wheel: $wheel"
        if "$PIP" install --no-deps "$wheel" >/dev/null 2>&1 && already_importable "$pipname"; then
            record "$pipname" "$specline" "INSTALLED(wheel)" "$wheel"
            return
        fi
        echo "   wheel install for $wheel did not result in an importable package -- rolling back"
        "$PIP" uninstall -y "$pipname" >/dev/null 2>&1 || true
        if [ "$IS_JETSON" = true ]; then
            # Unlike generic packages, don't fall through to a PyPI/index install here --
            # that would silently give a non-CUDA, wrong-arch build (see comment above).
            record "$pipname" "$specline" "FAILED" \
                "wheel $wheel installed but not importable (missing deps?) -- Jetson never falls back to pip for torch/torchvision"
            return
        fi
        echo "   falling back to pip index (non-Jetson)"
    fi

    if [ "$IS_JETSON" = true ]; then
        record "$pipname" "$specline" "FAILED" \
            "Jetson: no wheel found -- provide torch/torchvision wheel in $JETSON_WHEELS"
        return
    fi

    echo "-- installing $specline (pip index)"
    local log; log="$(mktemp)"
    if "$PIP" install "$specline" >"$log" 2>&1; then
        record "$pipname" "$specline" "INSTALLED(pip)" "pinned"
    else
        echo "   pinned install of '$specline' failed, retrying unpinned '$pipname'"
        if "$PIP" install "$pipname" >"$log" 2>&1; then
            record "$pipname" "$specline" "INSTALLED(pip)" "unpinned (pinned attempt failed)"
        else
            local reason; reason="$(grep -m1 -E "ERROR|error:" "$log" | head -c 120)"
            [ -z "$reason" ] && reason="pip install failed (see $log)"
            record "$pipname" "$specline" "FAILED" "$reason"
        fi
    fi
    rm -f "$log"
}

# --- what's in the local wheel cache, before we start installing ---
echo ""
echo "=== local wheel cache: $JETSON_WHEELS ==="
if [ -d "$JETSON_WHEELS" ]; then
    WHEEL_LIST="$(find "$JETSON_WHEELS" -maxdepth 1 -iname '*.whl' 2>/dev/null | sort)"
    if [ -n "$WHEEL_LIST" ]; then
        while IFS= read -r w; do echo "  found: $(basename "$w")"; done <<< "$WHEEL_LIST"
    else
        echo "  (no .whl files found)"
    fi
else
    echo "  (directory does not exist)"
fi

# --- 2. dependencies, one at a time (package list mirrors requirements.txt) ---
echo ""
echo "=== installing dependencies (one at a time, resilient) ==="

install_package "numpy" "numpy>=1.24"
install_package "opencv-python" "opencv-python>=4.8"   # SKIPPED entirely if `import cv2`
                                                         # already works (e.g. JetPack-provided)
install_package "Pillow" "Pillow>=10.0"
install_package "scipy" "scipy>=1.11"

handle_torch_family "torch" "torch>=2.0"
handle_torch_family "torchvision" "torchvision>=0.15"

# cython<3 + tensorboard MUST be importable before torchreid is attempted --
# its setup.py imports the torchreid package itself, which needs numpy/scipy
# already importable, and separately needs tensorboard for a build-time import
# in torchreid/engine/engine.py that upstream doesn't declare as a dependency.
install_package "cython" "cython<3"
install_package "tensorboard" "tensorboard"
install_package "gdown" "gdown>=5.0"

install_package "motmetrics" "motmetrics>=1.4"
install_package "matplotlib" "matplotlib>=3.7"
install_package "pytest" "pytest>=8.0"

# torchreid: installed LAST, only once numpy is importable. Same wheel-first
# check as everything else; if no wheel and no numpy yet, SKIPPED (nothing to
# build against); otherwise pip from source with --no-build-isolation so its
# setup.py builds against this venv (which now has numpy/scipy/cython/
# tensorboard) instead of an empty isolated PEP517 build env.
echo "-- torchreid (from source or wheel, after numpy/cython/tensorboard)"
if already_importable "torchreid"; then
    record "torchreid" "git+deep-person-reid" "PRESENT" "already importable (v$(imported_version torchreid))"
else
    TORCHREID_FROM_WHEEL=false
    wheel="$(find_wheel "torchreid")"
    if [ -n "$wheel" ]; then
        echo "-- installing torchreid from local wheel: $wheel"
        if "$PIP" install --no-deps "$wheel" >/dev/null 2>&1 && already_importable "torchreid"; then
            record "torchreid" "git+deep-person-reid" "INSTALLED(wheel)" "$wheel"
            TORCHREID_FROM_WHEEL=true
        else
            echo "   wheel install for $wheel did not result in an importable torchreid -- rolling back, falling back to source build"
            "$PIP" uninstall -y torchreid >/dev/null 2>&1 || true
        fi
    fi
    if [ "$TORCHREID_FROM_WHEEL" = true ]; then
        : # already recorded above
    elif ! already_importable "numpy"; then
        record "torchreid" "git+deep-person-reid" "SKIPPED" "numpy not importable, cannot build torchreid"
    else
        log="$(mktemp)"
        if "$PIP" install --no-build-isolation \
            "git+https://github.com/KaiyangZhou/deep-person-reid.git" >"$log" 2>&1; then
            record "torchreid" "git+deep-person-reid" "INSTALLED(pip)" "from source, --no-build-isolation"
        else
            reason="$(grep -m1 -E "ERROR|error:" "$log" | head -c 120)"
            [ -z "$reason" ] && reason="pip install failed (see $log)"
            record "torchreid" "git+deep-person-reid" "FAILED" "$reason"
        fi
        rm -f "$log"
    fi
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
printf "%-14s %-24s %-14s %s\n" "package" "required" "status" "note"
printf "%-14s %-24s %-14s %s\n" "-------" "--------" "------" "----"
n_ok=0
n_missing=0
for i in "${!STATUS_NAMES[@]}"; do
    printf "%-14s %-24s %-14s %s\n" "${STATUS_NAMES[$i]}" "${STATUS_REQUIRED[$i]}" "${STATUS_STATES[$i]}" "${STATUS_NOTES[$i]}"
    case "${STATUS_STATES[$i]}" in
        INSTALLED*|PRESENT) n_ok=$((n_ok + 1)) ;;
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
