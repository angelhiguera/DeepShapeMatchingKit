#!/bin/bash
#SBATCH --job-name=semantic-partfield
#SBATCH --account=ag_ifi_blum
#SBATCH --partition=mlgpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
set -eo pipefail
module load Python/3.10.8-GCCcore-12.2.0
source "$HOME/.venvs/partfield/bin/activate"
set -u
jobdir="$SLURM_SUBMIT_DIR/runtime-$SLURM_JOB_ID"
mkdir -p "$jobdir/tmp" "$jobdir/cache"
export TMPDIR="$jobdir/tmp" XDG_CACHE_HOME="$jobdir/cache" MPLCONFIGDIR="$jobdir/cache/matplotlib"
export PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_PATH="$jobdir/cache/cuda" TRITON_CACHE_DIR="$jobdir/cache/triton"
export TORCH_HOME="$jobdir/cache/torch" HF_HUB_OFFLINE=1 WANDB_MODE=disabled
cd "$jobdir"
python -u "$SLURM_SUBMIT_DIR/partfield_batch.py" --work "$1" --manifest "$2" \
    --partfield "$HOME/PartField" --train "${TRAIN_ROOT:-/lustre/scratch/data/s23ahigu_hpc-echomatch/gc-ppsm/PARTIALSMAL/train}" --reuse-cow
