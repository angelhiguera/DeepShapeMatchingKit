#!/bin/bash
#SBATCH --job-name=expanded-rnc
#SBATCH --partition=mlgpu_short
#SBATCH --account=ag_ifi_blum
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=01:00:00
set -eo pipefail
module load Python/3.10.8-GCCcore-12.2.0
source "$HOME/.venvs/deepshapematchingkit/bin/activate"
set -u
arm=${1:?arm}
shift
work="$SLURM_SUBMIT_DIR/$arm-$SLURM_JOB_ID"
mkdir "$work"
mkdir -p "$work/tmp" "$work/cache" "$work/train"
export TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache" MPLCONFIGDIR="$work/cache/matplotlib"
export PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_PATH="$work/cache/cuda" TORCH_HOME="$work/cache/torch"
export WANDB_MODE=disabled HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
official=/lustre/scratch/data/s23ahigu_hpc-echomatch/gc-ppsm/PARTIALSMAL/train
ln -s "$official/maps" "$official/shapes" "$work/train/"
cp -as "$official/dino" "$official/diffusion" "$work/train/"
cd "$SLURM_SUBMIT_DIR/code"
exec python -u -m scripts.semantic_overlap.expanded_rnc "$arm" "$work/results" --train "$work/train" "$@"
