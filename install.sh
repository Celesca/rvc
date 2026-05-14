#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────
# install.sh — RVC v2 Song Pipeline Installer
# Handles Python 3.14 compatibility step by step
# Usage: bash install.sh
# ─────────────────────────────────────────────────────────────

set -e

BOLD='\033[1m'
CYAN='\033[0;36m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'  # No Color

info()    { echo -e "${CYAN}ℹ${NC}  $1"; }
ok()      { echo -e "${GREEN}✔${NC}  $1"; }
warn()    { echo -e "${YELLOW}⚠${NC}  $1"; }
err()     { echo -e "${RED}✘${NC}  $1"; exit 1; }
section() { echo -e "\n${BOLD}━━━ $1 ━━━${NC}"; }

echo -e "${BOLD}🎤  RVC v2 Song Pipeline — Installer${NC}"
echo    "    Python 3.14-compatible installation"
echo

# ── Check Python ──────────────────────────────────────────────
section "Checking Python"
PYTHON=$(which python3 || which python)
PY_VERSION=$($PYTHON --version 2>&1)
info "Using: $PYTHON ($PY_VERSION)"

# ── Check ffmpeg ──────────────────────────────────────────────
section "Checking ffmpeg"
if command -v ffmpeg &>/dev/null; then
    ok "ffmpeg found: $(ffmpeg -version 2>&1 | head -1)"
else
    warn "ffmpeg not found!"
    if [[ "$OSTYPE" == "darwin"* ]]; then
        warn "Install with: brew install ffmpeg"
    else
        warn "Install with: sudo apt install ffmpeg"
    fi
    echo "  ffmpeg is required for audio conversion. Please install it and re-run."
    exit 1
fi

# ── Activate venv if it exists ────────────────────────────────
section "Virtual Environment"
if [ -f "venv/bin/activate" ]; then
    info "Activating existing venv..."
    source venv/bin/activate
else
    info "Creating virtual environment..."
    $PYTHON -m venv venv
    source venv/bin/activate
fi
ok "venv active: $(which python)"

# ── Step 1: Build tools (MUST be first on Python 3.14) ───────
section "Step 1/6 — Build Tools"
pip install --upgrade pip setuptools wheel
ok "Build tools installed"

# ── Step 2: NumPy 2.x (has Python 3.14 wheels) ───────────────
section "Step 2/6 — NumPy & SciPy"
pip install "numpy>=2.0.0" "scipy>=1.13.0"
ok "NumPy & SciPy installed"

# ── Step 3: PyTorch ───────────────────────────────────────────
section "Step 3/6 — PyTorch"
# Detect device for appropriate torch variant
if [[ "$OSTYPE" == "darwin"* ]]; then
    info "macOS detected — installing CPU/MPS torch..."
    # MPS support: standard macOS torch wheel
    pip install torch torchaudio
else
    info "Trying CUDA torch first..."
    pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121 || \
    pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
fi
ok "PyTorch installed"

# ── Step 4: Demucs ───────────────────────────────────────────
section "Step 4/6 — Demucs (vocal separator)"
pip install demucs>=4.0.0
ok "Demucs installed"

# ── Step 5: rvc-python (needs --no-build-isolation) ──────────
section "Step 5/6 — rvc-python (RVC v2 inference)"
info "Installing rvc-python with --no-build-isolation (Python 3.14 workaround)..."
pip install rvc-python --no-build-isolation || {
    warn "rvc-python failed. Trying fallback install..."
    pip install rvc-python --no-build-isolation --no-deps
    # Install rvc-python's deps manually
    pip install librosa soundfile praat-parselmouth pyworld faiss-cpu
}
ok "rvc-python installed"

# ── Step 6: Remaining deps ───────────────────────────────────
section "Step 6/6 — Remaining Dependencies"
pip install \
    soundfile>=0.12.1 \
    pydub>=0.25.1 \
    "librosa>=0.10.2" \
    ffmpeg-python>=0.2.0 \
    "gradio>=4.0.0" \
    "tqdm>=4.65.0" \
    "rich>=13.0.0" \
    "huggingface_hub>=0.23.0"
ok "All remaining dependencies installed"

# ── Done ─────────────────────────────────────────────────────
echo
echo -e "${GREEN}${BOLD}✅  Installation complete!${NC}"
echo
echo "Next steps:"
echo "  1. Drop your song into:        input/"
echo "  2. Drop your RVC model into:   models/"
echo "  3. Run the pipeline:           python pipeline.py --song input/song.mp3 --model models/voice.pth"
echo "  4. Or launch the Web UI:       python app.py"
echo
