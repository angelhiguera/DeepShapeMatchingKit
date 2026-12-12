#!/bin/bash
# Run only after Marvin preflight and approval for the checkpoint and wheels.
set -eo pipefail
module load Python/3.10.8-GCCcore-12.2.0
set -u
root=$(pwd -P)
test -f "$root/qwen3_vl.json"
test ! -e "$root/venv"
test ! -e "$root/hf"
mkdir "$root/setup-tmp" "$root/hf"
export TMPDIR="$root/setup-tmp" HF_HOME="$root/hf" XDG_CACHE_HOME="$root/setup-tmp/cache"
export PIP_REQUIRE_VIRTUALENV=true PIP_CONFIG_FILE=/dev/null
unset PYTHONPATH PIP_TARGET PIP_PREFIX PIP_USER PYTHONUSERBASE
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_DISABLE_TELEMETRY=1
python -m venv "$root/venv"
py="$root/venv/bin/python"
"$py" -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu121 torch==2.5.1 torchvision==0.20.1
"$py" -m pip install --no-cache-dir transformers==4.57.3 trimesh==4.5.3 Pillow==11.3.0
"$py" -m pip check
"$py" -m pip freeze > "$root/setup-tmp/pip-freeze.txt"
"$py" - <<'PY'
import json
from huggingface_hub import snapshot_download
with open("qwen3_vl.json") as f:
    cfg = json.load(f)
snapshot_download(cfg["model"], revision=cfg["revision"],
                  allow_patterns=["*.safetensors", "*.json", "merges.txt"])
PY
