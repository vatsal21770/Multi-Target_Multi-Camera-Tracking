#!/usr/bin/env bash
# One-time setup after clone: venv, deps, dataset, ReID weights, device check.
# Safe to re-run -- every step is skip-if-present. Runs unchanged on a CPU box
# or a Jetson (see the NOTE printed below for the one manual Jetson step).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "=== MTMC setup ==="
echo "repo root: $REPO_ROOT"

# --- 1. virtualenv ---
if [ ! -d ".venv" ]; then
    echo "-- creating .venv"
    python3 -m venv .venv
else
    echo "-- .venv already exists, skipping creation"
fi

PY="$REPO_ROOT/.venv/bin/python"
PIP="$REPO_ROOT/.venv/bin/pip"

echo "-- installing requirements.txt (torchreid built separately below)"
# torchreid's setup.py imports the torchreid package itself (to read __version__),
# which needs numpy/scipy/torch already importable. If pip happens to use an
# isolated PEP517 build env for it (depends on whether "wheel" is already present --
# not reliable to assume either way), that isolated env does NOT have them and the
# build fails with "ModuleNotFoundError: No module named 'numpy'" (verified in testing).
# Fix: install everything else first, then install torchreid with --no-build-isolation
# so it builds against the venv we just populated instead of an empty isolated one.
NO_TORCHREID_REQ="$(mktemp)"
trap 'rm -f "$NO_TORCHREID_REQ"' EXIT
grep -v '^torchreid ' requirements.txt > "$NO_TORCHREID_REQ"
"$PIP" install -r "$NO_TORCHREID_REQ"

echo "-- installing torchreid from source (--no-build-isolation, see comment above)"
"$PIP" install --no-build-isolation "git+https://github.com/KaiyangZhou/deep-person-reid.git"

cat <<'EOF'

NOTE (Jetson only): torch, torchvision, and opencv must come from NVIDIA
JetPack/L4T wheels or the NGC container on Jetson (ARM64+CUDA) -- plain
`pip install torch` does NOT give you a CUDA-enabled build there, and
torch.cuda.is_available() will silently be False. Install those three via
JetPack BEFORE running this script (pip will then see them already satisfied
and skip reinstalling); do not let this script's pip install pull generic
PyPI wheels for them on a Jetson. See CLAUDE.md's "Device & platform
compatibility" section for details.

EOF

# --- 2. dataset (see DATA.md for manual instructions / URLs) ---
if [ ! -d "data" ] || [ -z "$(ls -A data 2>/dev/null)" ]; then
    echo "-- data/ missing or empty, fetching dataset (see DATA.md)"
    mkdir -p data/video data/calib data/gt
    curl -fL -o data/video/6p-c0.avi https://documents.epfl.ch/groups/c/cv/cvlab-pom-video1/www/6p-c0.avi
    curl -fL -o data/video/6p-c1.avi https://documents.epfl.ch/groups/c/cv/cvlab-pom-video1/www/6p-c1.avi
    curl -fL -o data/video/6p-c2.avi https://documents.epfl.ch/groups/c/cv/cvlab-pom-video1/www/6p-c2.avi
    curl -fL -o data/video/6p-c3.avi https://documents.epfl.ch/groups/c/cv/cvlab-pom-video1/www/6p-c3.avi
    curl -fL -o data/calib/calibration-6p.txt https://www.epfl.ch/labs/cvlab/wp-content/uploads/2018/08/calibration-6p.txt
    curl -fL -o data/gt/gt_lab_6p.txt https://www.epfl.ch/labs/cvlab/wp-content/uploads/2018/08/gt_lab_6p.txt
else
    echo "-- data/ already present, skipping dataset download"
fi

# --- 3. ReID weights (osnet_x1_0, Market1501-pretrained) ---
WEIGHTS="weights/osnet_x1_0_market1501.pth"
if [ ! -f "$WEIGHTS" ]; then
    echo "-- fetching OSNet Market1501 weights -> $WEIGHTS"
    mkdir -p weights
    "$PY" -c "import gdown; gdown.download(id='1vduhq5DpN2q1g4fYEZfPI17MJeh9qyrA', output='$WEIGHTS', quiet=False)"
else
    echo "-- $WEIGHTS already present, skipping"
fi

# --- 4. verify device setup ---
echo "-- device report"
"$PY" src/utils/device.py

echo "=== setup complete ==="
echo "next: ./scripts/run.sh"
