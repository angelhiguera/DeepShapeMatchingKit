#!/bin/bash
#SBATCH --job-name=qwen-restricted
#SBATCH --account=ag_ifi_blum
#SBATCH --partition=mlgpu_short
#SBATCH --gres=gpu:a40:1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
set -eo pipefail
module load Python/3.10.8-GCCcore-12.2.0
set -u
root="$SLURM_SUBMIT_DIR"
runtime=$(mktemp -d "$root/runtime-$SLURM_JOB_ID-XXXXXX")
cd "$runtime"
mkdir -p "$runtime/cache/torch/kernels"
export TMPDIR="$runtime" XDG_CACHE_HOME="$runtime/cache" HF_HOME="$root/hf"
export CUDA_CACHE_PATH="$runtime/cuda" TRITON_CACHE_DIR="$runtime/triton"
unset PYTHONPATH PYTHONUSERBASE
export PYTHONUTF8=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
nvidia-smi
"$root/venv/bin/python" -u "$root/restricted_run.py" --config "$root/qwen3_vl.json" \
    --inputs "$root/inputs" --output "$root/$1" --mode "$1"
