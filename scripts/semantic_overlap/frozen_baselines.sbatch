#!/bin/bash
#SBATCH --job-name=semantic-baselines
#SBATCH --account=ag_ifi_blum
#SBATCH --partition=mlgpu_short
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4
set -eo pipefail
module load Python/3.10.8-GCCcore-12.2.0
source "$HOME/.venvs/deepshapematchingkit/bin/activate"
set -u
jobdir="$SLURM_SUBMIT_DIR/runtime-$SLURM_JOB_ID"
mkdir -p "$jobdir/tmp" "$jobdir/cache"
export TMPDIR="$jobdir/tmp" XDG_CACHE_HOME="$jobdir/cache" MPLCONFIGDIR="$jobdir/cache/matplotlib"
export PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_PATH="$jobdir/cache/cuda" TRITON_CACHE_DIR="$jobdir/cache/triton"
export TORCH_HOME="$jobdir/cache/torch" HF_HUB_OFFLINE=1 WANDB_MODE=disabled
cd "$jobdir"
repo="$HOME/DeepShapeMatchingKit"
export PYTHONPATH="$repo:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
python -u "$SLURM_SUBMIT_DIR/frozen_baselines.py" --checkpoint "$repo/experiments/semantic_overlap/semantic_overlap_psmal_bce/models/final.pth" \
  --train "${TRAIN_ROOT:-/lustre/scratch/data/s23ahigu_hpc-echomatch/gc-ppsm/PARTIALSMAL/train}" \
  --manifest "$SLURM_SUBMIT_DIR/partialsmal-pilot.json" --annotations "$1" --out "$jobdir" "${@:2}"
