#!/bin/bash
#SBATCH --job-name=anatomical-pilot
#SBATCH --account=ag_ifi_blum
#SBATCH --partition=mlgpu_short
#SBATCH --gres=gpu:a40:1
#SBATCH --time=00:20:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4
set -eo pipefail
module load Python/3.10.8-GCCcore-12.2.0
source "$HOME/.venvs/deepshapematchingkit/bin/activate"
set -u
mode=${1:?Specify a smoke, controlled or diagnostic arm}
case "$mode" in
    smoke|anatomical_e0|anatomical_e1|diagnostic_E0|diagnostic_E1|heldout_1000) ;;
    *) exit 2 ;;
esac
work="$SLURM_SUBMIT_DIR/run-$SLURM_JOB_ID"
mkdir "$work"
mkdir -p "$work/tmp" "$work/cache" "$work/data/PARTIALSMAL"
export TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache" MPLCONFIGDIR="$work/cache/matplotlib"
export PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_PATH="$work/cache/cuda" TRITON_CACHE_DIR="$work/cache/triton"
export TORCH_HOME="$work/cache/torch" HF_HUB_OFFLINE=1 WANDB_MODE=disabled
export PYTHONPATH="$work/code:${PYTHONPATH:-}"
cp -R "$SLURM_SUBMIT_DIR/code" "$work/code"
cd "$work/code"
official=/lustre/scratch/data/s23ahigu_hpc-echomatch/gc-ppsm/PARTIALSMAL
prepare_split() {
    local split=$1 view="$work/data/PARTIALSMAL/$1"
    mkdir "$view"
    ln -s "$official/$split/maps" "$official/$split/shapes" "$view/"
    # Private directories of links. Cache misses or invalidations stay local.
    cp -as "$official/$split/dino" "$official/$split/diffusion" "$view/"
}
if [[ $mode == heldout_1000 ]]; then
    prepare_split test
    exec python -u -m scripts.semantic_overlap.anatomical_heldout "$work/heldout"
fi
prepare_split train
if [[ $mode == smoke ]]; then
    python -u -m scripts.semantic_overlap.anatomical_smoke
elif [[ $mode == diagnostic_* ]]; then
    python -u -m scripts.semantic_overlap.anatomical_diagnostic "${mode#diagnostic_}" "$work/diagnostic"
else
    python -u train.py --opt "options/semantic_overlap/train/$mode.yaml"
    test -s "experiments/semantic_overlap/$mode/models/final.pth"
    prepare_split test
    python -u test.py --opt "options/semantic_overlap/test/$mode.yaml"
fi
