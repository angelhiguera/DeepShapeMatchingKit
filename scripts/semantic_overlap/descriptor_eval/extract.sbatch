#!/bin/bash
#SBATCH --account=ag_ifi_blum
#SBATCH --partition=mlgpu_short
#SBATCH --gres=gpu:a40:1
#SBATCH --time=00:07:00
#SBATCH --mem=12G
#SBATCH --cpus-per-task=4
set -eo pipefail
module load Python/3.10.8-GCCcore-12.2.0
source "$HOME/.venvs/deepshapematchingkit/bin/activate"
set -u
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
export MPLCONFIGDIR="$SLURM_SUBMIT_DIR/mpl-$SLURM_JOB_ID"
cd "$SLURM_SUBMIT_DIR/code"
python -m scripts.semantic_overlap.descriptor_eval.extract --weights "$SLURM_SUBMIT_DIR/weights" \
  --echo "$HOME/DeepShapeMatchingKit/checkpoints/echo_match/echo_match_psmal_dino.pth" \
  --train "${1:?train directory}" --out "$SLURM_SUBMIT_DIR/fields-$SLURM_JOB_ID"
