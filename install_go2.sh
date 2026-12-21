#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'HELP'
Usage: ./install_go2.sh

Prepare the project on an Ubuntu-based NVIDIA Jetson connected to the Go2.
The script installs system packages with sudo and keeps Python in .venv.

Optional environment variables:
  PYTHON              Base interpreter, defaults to /usr/bin/python3
  TORCH_WHEEL          NVIDIA PyTorch wheel path or URL for your JetPack
  TORCHVISION_WHEEL    Matching CUDA torchvision wheel path or URL
  TORCHVISION_REF      Build torchvision from this tag if no wheel is supplied
  JOBS                Parallel build jobs, defaults to 2

JetPack 5.1.1 with Python 3.8 has a built-in wheel and torchvision tag.
For other JetPack releases, see README.md or README.sl.md.
HELP
}

fail() {
    printf '%s\n' "$*" >&2
    exit 1
}

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    usage
    exit 0
fi
[[ $# == 0 ]] || fail 'Use --help for installation options.'
[[ $EUID != 0 ]] || fail 'Run as your regular user. The script calls sudo for system packages.'
[[ $(uname -m) == aarch64 && -r /etc/nv_tegra_release ]] || fail 'Start with an Ubuntu-based NVIDIA Jetson Linux (L4T) image for your board.'

root=$(cd -- "$(dirname -- "$0")" && pwd)
base_python=${PYTHON:-/usr/bin/python3}
venv="$root/.venv"
work="$root/.deps"
python="$venv/bin/python"
jobs=${JOBS:-2}
[[ $jobs =~ ^[1-9][0-9]*$ ]] || fail 'JOBS must be a positive integer.'

# Reuse the CUDA builds if this environment already has them.
if [[ -x $python ]] && "$python" -c 'import torch; assert torch.version.cuda' >/dev/null 2>&1; then
    have_torch=1
else
    have_torch=0
fi
if [[ -x $python ]] && "$python" -c 'import torch; from torchvision.ops import nms; nms(torch.zeros((1, 4), device="cuda"), torch.ones(1, device="cuda"), .5)' >/dev/null 2>&1; then
    have_vision=1
else
    have_vision=0
fi
if [[ ${TORCH_WHEEL:-} || $have_torch == 0 ]]; then
    have_vision=0
fi

if [[ ${TORCH_WHEEL:-} != https://* && -n ${TORCH_WHEEL:-} ]]; then
    TORCH_WHEEL=$(realpath -e -- "$TORCH_WHEEL")
fi
if [[ ${TORCHVISION_WHEEL:-} != https://* && -n ${TORCHVISION_WHEEL:-} ]]; then
    TORCHVISION_WHEEL=$(realpath -e -- "$TORCHVISION_WHEEL")
fi

if grep -q '^# R35 .*REVISION: 3\.1,' /etc/nv_tegra_release; then
    default_torch='https://developer.download.nvidia.com/compute/redist/jp/v511/pytorch/torch-2.0.0+nv23.05-cp38-cp38-linux_aarch64.whl'
    if [[ -z ${TORCH_WHEEL:-} && $have_torch == 0 ]]; then
        TORCH_WHEEL=$default_torch
    fi
    if [[ ${TORCH_WHEEL:-} == "$default_torch" ]] ||
        { [[ -z ${TORCH_WHEEL:-} && $have_torch == 1 ]] &&
          "$python" -c 'import torch; assert torch.__version__ == "2.0.0+nv23.5"' >/dev/null 2>&1; }; then
        TORCHVISION_REF=${TORCHVISION_REF:-v0.15.1}
    fi
fi
if [[ $have_torch == 0 && -z ${TORCH_WHEEL:-} ]]; then
    fail 'Set TORCH_WHEEL to the CUDA build for this JetPack and Python version (see README.md).'
fi
if [[ $have_vision == 0 && -z ${TORCHVISION_WHEEL:-} && -z ${TORCHVISION_REF:-} ]]; then
    fail 'Set TORCHVISION_WHEEL or TORCHVISION_REF to match PyTorch (see README.md).'
fi
cd "$root"

sudo apt-get update
sudo apt-get install -y --no-install-recommends \
    python3 python3-dev python3-pip python3-venv build-essential cmake ninja-build git ca-certificates \
    pkg-config libusb-1.0-0-dev libudev-dev libssl-dev libopenblas-dev libopenmpi-dev \
    libjpeg-dev libpng-dev libgl1 libglib2.0-0 libxkbcommon-x11-0 libxcb-xinerama0

if [[ ! -x ${CUDA_HOME:-/usr/local/cuda}/bin/nvcc ]] || ! ldconfig -p | grep 'libcudnn\.so' >/dev/null; then
    sudo apt-get install -y nvidia-jetpack
fi
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH="$CUDA_HOME/bin:$PATH"
export MAX_JOBS="$jobs"

if [[ ! -x $python ]]; then
    "$base_python" -m venv "$venv"
fi
"$python" -c 'import sys; assert sys.version_info >= (3, 8), "Python 3.8 or newer is required"'
if [[ ${TORCH_WHEEL:-} == *cp38-cp38* ]]; then
    "$python" -c 'import sys; assert sys.version_info[:2] == (3, 8), "The selected wheel requires Python 3.8"'
fi
"$python" -m pip install --upgrade pip 'setuptools<81' wheel
"$python" -m pip install 'numpy>=1.24,<2' pillow requests
if [[ ${TORCH_WHEEL:-} ]]; then
    "$python" -m pip install "$TORCH_WHEEL"
fi
if ! "$python" -c 'import torch; assert torch.cuda.is_available(); torch.empty(1, device="cuda")'; then
    fail 'CUDA PyTorch did not start. Check the JetPack wheel, CUDA libraries and any cuSPARSELt requirement in the NVIDIA guide.'
fi
if [[ ${TORCHVISION_WHEEL:-} ]]; then
    "$python" -m pip install --no-deps "$TORCHVISION_WHEEL"
elif [[ $have_vision == 0 ]]; then
    torch_version=$("$python" -c 'import torch; print(torch.__version__)')
    FORCE_CUDA=1 BUILD_VERSION="${TORCHVISION_REF#v}" PYTORCH_VERSION="$torch_version" \
        "$python" -m pip install --no-build-isolation --no-deps --force-reinstall "git+https://github.com/pytorch/vision.git@$TORCHVISION_REF"
fi

mkdir -p "$work"
export CYCLONEDDS_HOME="$work/cyclonedds"

if [[ ! -f $CYCLONEDDS_HOME/lib/libddsc.so ]]; then
    if [[ ! -d $work/cyclonedds-src/.git ]]; then
        git clone --depth 1 --branch 0.10.2 https://github.com/eclipse-cyclonedds/cyclonedds.git "$work/cyclonedds-src"
    fi
    cmake -S "$work/cyclonedds-src" -B "$work/cyclonedds-build" \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$CYCLONEDDS_HOME" -DCMAKE_INSTALL_LIBDIR=lib
    cmake --build "$work/cyclonedds-build" --parallel "$jobs"
    cmake --install "$work/cyclonedds-build"
fi
"$python" -m pip install --no-binary=cyclonedds cyclonedds==0.10.2

# Keep pip from replacing Jetson's CUDA wheels with the usual PyPI builds.
"$python" -c 'from importlib.metadata import version; print("torch==" + version("torch")); print("torchvision==" + version("torchvision"))' \
    > "$work/torch-constraints.txt"
"$python" -m pip install -c "$work/torch-constraints.txt" -r requirements.txt -r test_models/jetson/requirements.txt \
    'git+https://github.com/unitreerobotics/unitree_sdk2_python.git' 'git+https://github.com/ultralytics/CLIP.git'

# RSUSB lets RealSense use libusb with the existing Jetson kernel.
if ! "$python" -c 'import pyrealsense2 as rs; assert callable(rs.pipeline)' >/dev/null 2>&1; then
    rs_source="$work/librealsense-src"
    rs_prefix="$work/librealsense"
    site_packages=$("$python" -c 'import sysconfig; print(sysconfig.get_path("platlib"))')
    if [[ ! -d $rs_source/.git ]]; then
        git clone --depth 1 --branch v2.55.1 https://github.com/realsenseai/librealsense.git "$rs_source"
    fi
    cmake -S "$rs_source" -B "$work/librealsense-build" \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$rs_prefix" -DCMAKE_INSTALL_LIBDIR=lib \
        -DCMAKE_INSTALL_RPATH="$rs_prefix/lib" -DFORCE_RSUSB_BACKEND=ON -DBUILD_PYTHON_BINDINGS=ON \
        -DPYTHON_EXECUTABLE="$python" -DPython_EXECUTABLE="$python" -DPYTHON_INSTALL_DIR="$site_packages/pyrealsense2" \
        -DBUILD_EXAMPLES=OFF -DBUILD_GRAPHICAL_EXAMPLES=OFF -DBUILD_TOOLS=OFF -DBUILD_UNIT_TESTS=OFF -DIMPORT_DEPTH_CAM_FW=OFF
    cmake --build "$work/librealsense-build" --parallel "$jobs"
    cmake --install "$work/librealsense-build"
fi
rules="$work/librealsense-src/config/99-realsense-libusb.rules"
if [[ -f $rules ]] && ! cmp -s "$rules" /etc/udev/rules.d/99-realsense-libusb.rules; then
    sudo install -m 644 "$rules" /etc/udev/rules.d/99-realsense-libusb.rules
    sudo udevadm control --reload-rules
fi

"$python" - <<'PY'
from pathlib import Path
from shutil import copy2

import cv2
import pyrealsense2 as rs
import torch
from cyclonedds.domain import DomainParticipant
from torchvision.ops import nms
from ultralytics import YOLO, YOLOE
from ultralytics.utils.downloads import attempt_download_asset
from unitree_sdk2py.go2.obstacles_avoid.obstacles_avoid_client import ObstaclesAvoidClient
from unitree_sdk2py.go2.vui.vui_client import VuiClient

nms(torch.tensor([[0., 0., 10., 10.]], device='cuda'), torch.ones(1, device='cuda'), .5)
assert callable(rs.pipeline)

# Have the models ready so the first run can start without internet access.
for name in ('models/yolo11n-seg.pt', 'models/yoloe-26n-seg.pt', 'mobileclip2_b.ts'):
    path = Path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    downloaded = Path(attempt_download_asset(path))
    if not downloaded.is_file():
        raise SystemExit(f'Asset download failed: {path}')
    if downloaded.resolve() != path.resolve():
        copy2(downloaded, path)
print(f'CUDA: {torch.cuda.get_device_name(0)}. OpenCV: {cv2.__version__}.')
PY

printf '\nInstallation complete. Reconnect RealSense before running ./start.sh.\n'
