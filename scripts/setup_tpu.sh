#!/usr/bin/env bash
# Run on an existing course TPU VM. Never creates or reserves a TPU session.
set -euo pipefail

mode=check
backend=torchtpu
python_bin=${PYTHON_BIN:-python3.11}
repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
venv_dir=${ECE661_VENV:-"$repo_dir/.venv"}

usage() {
  cat <<'EOF'
Usage: bash scripts/setup_tpu.sh [--plan|--check|--install] [--backend torchtpu|xla]
  --plan     Print the installation plan; do not install or initialize a device.
  --check    Check an existing environment and run a small device operation (default).
  --install  Create/reuse an isolated venv, install the pinned stack, then check it.
Variables: PYTHON_BIN (default python3.11), ECE661_VENV (default REPO/.venv).
Requirements: existing Linux x86_64 TPU VM, Python 3.11/3.12, mounted /mnt/group.
EOF
}

while (($#)); do
  case "$1" in
    --plan) mode=plan ;;
    --check) mode=check ;;
    --install) mode=install ;;
    --backend)
      shift
      (($#)) || { usage >&2; exit 2; }
      backend=$1
      ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
  shift
done
case "$backend" in
  torchtpu) requirement_file="$repo_dir/requirements-tpu.txt" ;;
  xla) requirement_file="$repo_dir/requirements-xla.txt" ;;
  *) echo 'Backend must be torchtpu or xla.' >&2; exit 2 ;;
esac

if [[ "$mode" == plan ]]; then
  printf 'Backend: %s\nPython: %s\nVenv: %s\nRequirements: %s\n' \
    "$backend" "$python_bin" "$venv_dir" "$requirement_file"
  printf 'Installation is explicit: rerun with --install. No TPU reservation is made.\n'
  exit 0
fi

[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || {
  echo 'Run this script on the existing Linux x86_64 TPU VM.' >&2; exit 1;
}
command -v mountpoint >/dev/null && mountpoint -q /mnt/group || {
  echo '/mnt/group must be mounted. Check the course VM before installing.' >&2; exit 1;
}
[[ -w /mnt/group ]] || { echo '/mnt/group is not writable.' >&2; exit 1; }

if [[ "$mode" == install ]]; then
  command -v "$python_bin" >/dev/null || {
    echo "Missing $python_bin; set PYTHON_BIN to Python 3.11 or 3.12." >&2; exit 1;
  }
  "$python_bin" - <<'PY'
import platform
import sys
if sys.version_info[:2] not in {(3, 11), (3, 12)}:
    raise SystemExit("Use Python 3.11 or 3.12 for the shared TPU candidate.")
libc_name, libc_version = platform.libc_ver()
if libc_name != "glibc" or tuple(map(int, libc_version.split(".")[:2])) < (2, 31):
    raise SystemExit("TorchTPU candidate requires glibc >= 2.31.")
PY
  if [[ ! -e "$venv_dir" ]]; then
    "$python_bin" -m venv "$venv_dir"
  fi
fi
[[ -x "$venv_dir/bin/python" && -f "$venv_dir/pyvenv.cfg" ]] || {
  echo "No valid venv at $venv_dir; run --install or set ECE661_VENV." >&2; exit 1;
}
venv_python="$venv_dir/bin/python"

# Native and legacy plugin imports can conflict; do not mutate a mixed environment.
"$venv_python" - "$backend" <<'PY'
import importlib.metadata as md
import platform
import sys
if sys.version_info[:2] not in {(3, 11), (3, 12)}:
    raise SystemExit("The actual venv must use Python 3.11 or 3.12.")
if sys.prefix == sys.base_prefix:
    raise SystemExit("The selected Python is not running inside a virtual environment.")
libc_name, libc_version = platform.libc_ver()
if libc_name != "glibc" or tuple(map(int, libc_version.split(".")[:2])) < (2, 31):
    raise SystemExit("The shared TPU candidate requires glibc >= 2.31.")
backend = sys.argv[1]
conflict = "torch-xla" if backend == "torchtpu" else "torch-tpu"
try:
    md.version(conflict)
except md.PackageNotFoundError:
    pass
else:
    raise SystemExit(f"{conflict} is installed; choose a separate ECE661_VENV.")
PY

if [[ "$mode" == install ]]; then
  "$venv_python" -m pip install -r "$requirement_file"
  "$venv_python" -m pip install --no-deps -e "$repo_dir"
fi
"$venv_python" -m pip check
if [[ "$backend" == xla ]]; then
  export PJRT_DEVICE=TPU
fi
"$venv_python" - "$backend" <<'PY'
import importlib.metadata as md
import sys

backend = sys.argv[1]
expected = {"torch": "2.11.0+cpu", "torchvision": "0.26.0+cpu",
            "torch-tpu": "0.2.0", "libtpu": "0.0.50",
            "numpy": "2.3.3", "Pillow": "11.3.0"} if backend == "torchtpu" else {
            "torch": "2.9.0+cpu", "torchvision": "0.24.0+cpu",
            "torch-xla": "2.9.0", "libtpu": "0.0.21",
            "numpy": "2.3.3", "Pillow": "11.3.0"}
# Validate metadata before importing accelerator plugins or initializing devices.
for name, expected_version in expected.items():
    try:
        actual_version = md.version(name)
    except md.PackageNotFoundError:
        raise SystemExit(f"Missing {name}; candidate expects {expected_version}.") from None
    if actual_version != expected_version:
        raise SystemExit(f"{name}={actual_version}; candidate expects {expected_version}.")

import torch
import torchvision

if backend == "torchtpu":
    import torch_tpu  # Registers the native tpu device.
    if not torch.accelerator.is_available():
        raise SystemExit("No native TPU is available.")
    if torch.accelerator.device_count() != 1:
        raise SystemExit("This project expects one visible TPU device.")
    device = torch.device("tpu")
    synchronize = torch.accelerator.synchronize
else:
    import torch_xla
    import torch_xla.runtime as xr
    if xr.device_type() != "TPU" or xr.global_runtime_device_count() != 1:
        raise SystemExit("This project expects one visible XLA TPU device.")
    device = torch_xla.device()
    synchronize = lambda: torch_xla.sync(wait=True)
x = torch.ones((4, 4), dtype=torch.float32, device=device, requires_grad=True)
loss = (x @ x).sum()
loss.backward()
synchronize()
torch.testing.assert_close(x.grad.cpu(), torch.full((4, 4), 8.0))
for name in expected:
    print(f"{name}={md.version(name)}")
print(f"Device probe passed: {device}. Full model pilot is still required.")
PY
