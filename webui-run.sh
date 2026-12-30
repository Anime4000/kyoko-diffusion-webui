#!/usr/bin/env bash
# Checks the installation, installs what is missing, and starts the web page.
# Arguments are passed on to the server, for example: ./webui-run.sh --port 7870
# Your own settings go in webui-user.sh, see README.md.

ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)" || exit 1
cd "$ROOT" || exit 1

# Portable Python for computers without Python 3.11. It needs no root and stays in .python
PYTHON_URL="https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.11.18%2B20261215-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz"
PYTHON_SHA256=5f30d27b1b62ad31d6a229d8da25a8d331fecde5ee64f8aef0ed53be0dadd0a3

fail() {
    echo "Error: $1." >&2
    shift
    if [ $# -gt 0 ]; then printf '%s.\n' "$@" >&2; fi
    echo "Kyoko Diffusion was not started." >&2
    exit 1
}

MODELS=
PYTHON=
SERVER_ARGS=
# shellcheck source=/dev/null
if [ -f webui-user.sh ]; then . ./webui-user.sh; fi
set -f  # SERVER_ARGS is split at spaces, but * stays as it is
# shellcheck disable=SC2206
ARGS=($SERVER_ARGS "$@")
set +f

# --- models -------------------------------------------------------------------
if [ -z "$MODELS" ]; then
    MODELS="$ROOT/models"
    near="$ROOT/../stable-diffusion-webui/models"
    if [ ! -d "$MODELS/Stable-diffusion" ] && [ -d "$near/Stable-diffusion" ]; then MODELS="$near"; fi
fi
[ -d "$MODELS/Stable-diffusion" ] || fail "there is no folder $MODELS/Stable-diffusion" \
    "Create it and put an SDXL checkpoint in it, or set MODELS in webui-user.sh"
MODELS="$(cd "$MODELS" && pwd)"

# --- graphics card ------------------------------------------------------------
has_nvidia_driver() {
    [ -e /proc/driver/nvidia/version ] || nvidia-smi -L >/dev/null 2>&1 || /usr/lib/wsl/lib/nvidia-smi -L >/dev/null 2>&1
}

has_nvidia_card() {
    local card
    for card in /sys/bus/pci/devices/*; do
        [ "$(cat "$card/vendor" 2>/dev/null)" = 0x10de ] || continue
        case "$(cat "$card/class" 2>/dev/null)" in 0x03*) return 0 ;; esac
    done
    return 1
}

DEVICE=
previous=
for arg in "${ARGS[@]}"; do
    case "$arg" in --device=*) DEVICE="${arg#*=}" ;; esac
    if [ "$previous" = --device ]; then DEVICE="$arg"; fi
    previous="$arg"
done
if [ -z "$DEVICE" ]; then
    if has_nvidia_driver; then
        DEVICE=cuda
    elif has_nvidia_card; then
        fail "the NVIDIA driver is not installed or not loaded" \
            "Install it with the tools of your distribution and restart, on Ubuntu: sudo ubuntu-drivers install" \
            "Or use the CPU, which is very slow: ./webui-run.sh --device cpu"
    else
        DEVICE=cpu
        echo "Warning: no NVIDIA card was found. Images are made on the CPU. This is very slow and needs about 14 GB of free memory."
    fi
    ARGS=(--device "$DEVICE" "${ARGS[@]}")
fi

# --- Python -------------------------------------------------------------------
# Debian and Ubuntu have ensurepip in a package of its own (python3.11-venv)
is_usable() {
    "$1" -c "import sys, venv, ensurepip; sys.exit(sys.version_info[:2] != (3, 11))" >/dev/null 2>&1
}

download_python() {
    [ "$(uname -m)" = x86_64 ] || fail "Python 3.11 was not found" "Install it, or set PYTHON in webui-user.sh"
    local new="$ROOT/.python.new"
    echo "Python 3.11 was not found. Downloading it to .python (29 MB)"
    rm -rf "$new"
    mkdir "$new" || fail "cannot write to $ROOT"
    if command -v curl >/dev/null; then
        curl -fL --retry 3 --progress-bar -o "$new/python.tar.gz" "$PYTHON_URL"
    elif command -v wget >/dev/null; then
        wget -O "$new/python.tar.gz" "$PYTHON_URL"
    else
        fail "curl or wget is needed to download Python 3.11" "Install one of them, or set PYTHON in webui-user.sh"
    fi || fail "the download of Python 3.11 failed"
    echo "$PYTHON_SHA256  $new/python.tar.gz" | sha256sum -c --quiet || fail "the downloaded Python is damaged"
    tar -xzf "$new/python.tar.gz" -C "$new" || fail "the downloaded Python cannot be unpacked"
    rm -rf "$ROOT/.python"
    mv "$new/python" "$ROOT/.python" || fail "cannot write to $ROOT/.python"
    rm -rf "$new"
}

find_python() {
    if [ -n "$PYTHON" ]; then
        is_usable "$PYTHON" || fail "PYTHON in webui-user.sh is not a Python 3.11 with venv: $PYTHON"
        return
    fi
    for PYTHON in python3.11 python3 "$ROOT/.python/bin/python3.11" "$(uv python find --no-project 3.11 2>/dev/null)"; do
        if [ -n "$PYTHON" ] && is_usable "$PYTHON"; then return; fi
    done
    download_python
    PYTHON="$ROOT/.python/bin/python3.11"
    is_usable "$PYTHON" || fail "the downloaded Python does not start. It needs a distribution with glibc, not Alpine" \
        "Install Python 3.11, or set PYTHON in webui-user.sh"
}

VENV="$ROOT/.venv/bin/python"
if [ ! -e "$VENV" ] && [ ! -L "$VENV" ]; then
    find_python
    echo "Creating .venv"
    "$PYTHON" -m venv "$ROOT/.venv" || fail "cannot create .venv"
fi
"$VENV" -c "import pip" >/dev/null 2>&1 || fail "the Python in .venv does not start or has no pip" \
    "Delete the folder .venv and start again"

# --- packages -----------------------------------------------------------------
pip_run() {
    # /tmp is in memory on some distributions and too small for Torch
    mkdir -p "$ROOT/.venv/tmp"
    TMPDIR="$ROOT/.venv/tmp" "$VENV" -m pip "$@" --disable-pip-version-check
    local code=$?
    rm -rf "$ROOT/.venv/tmp"
    return $code
}

install_packages() {
    if [ "$DEVICE" = cpu ]; then
        echo "Installing the packages of requirements.txt, with Torch for the CPU. The first time this downloads about 500 MB."
        local torch
        mapfile -t torch < <(grep -oE '^torch(vision)?==[0-9.]+' requirements.txt)
        pip_run install --index-url https://download.pytorch.org/whl/cpu "${torch[@]}" || return 1
    else
        echo "Installing the packages of requirements.txt. The first time this downloads about 3 GB."
    fi
    pip_run install -r requirements.txt
}

if [ "$DEVICE" != cpu ] && compgen -G "$ROOT/.venv/lib/python3.11/site-packages/torch-*+cpu.dist-info" >/dev/null; then
    echo "Replacing the CPU version of Torch by the CUDA version"
    pip_run uninstall -y torch torchvision || fail "Torch cannot be removed"
fi
echo "Checking the installation"
"$VENV" scripts/check_install.py "$DEVICE"
case $? in
    0) ;;
    1)
        install_packages || fail "the packages were not installed"
        "$VENV" scripts/check_install.py "$DEVICE" || fail "the installation is not complete"
        ;;
    *) fail "the installation does not work" ;;
esac

# --- start --------------------------------------------------------------------
DIRS=(--ckpt-dir "$MODELS/Stable-diffusion")
if [ -d "$MODELS/Lora" ]; then DIRS+=(--lora-dir "$MODELS/Lora"); fi
if [ -d "$MODELS/ESRGAN" ]; then DIRS+=(--upscaler-dir "$MODELS/ESRGAN"); fi
if [ -d "$MODELS/RealESRGAN" ]; then DIRS+=(--upscaler-dir "$MODELS/RealESRGAN"); fi
if [ -d "$MODELS/../embeddings" ]; then DIRS+=(--embeddings-dir "$MODELS/../embeddings"); fi
mkdir -p wildcards
DIRS+=(--wildcards-dir "$ROOT/wildcards")
# Without a desktop Python would open a text browser in this terminal
if [ -n "$DISPLAY$WAYLAND_DISPLAY" ]; then DIRS+=(--autolaunch); fi
echo "Models: $MODELS"
exec "$VENV" -m kyoko.server "${DIRS[@]}" "${ARGS[@]}"
