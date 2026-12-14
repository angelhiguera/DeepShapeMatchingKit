#!/bin/bash
#SBATCH --job-name=E6-compare
#SBATCH --partition=intelsr_short
#SBATCH --account=ag_ifi_blum
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
set -eo pipefail
module load Python/3.10.8-GCCcore-12.2.0 X11/20221110-GCCcore-12.2.0 Mesa/22.2.4-GCCcore-12.2.0
source "$HOME/.venvs/deepshapematchingkit/bin/activate"
set -u
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export MPLCONFIGDIR="$SLURM_SUBMIT_DIR/mpl-$SLURM_JOB_ID" MPLBACKEND=Agg
cd "$SLURM_SUBMIT_DIR/code"
if [[ ${1:-compare} == prepare ]]; then
    python -u - <<'PYTHON'
from scripts.semantic_overlap.descriptor_eval import e4, e5, e6, score
(score.WORK / "dist").mkdir(parents=True, exist_ok=True)
score.distances()
e6.CACHE.mkdir(parents=True, exist_ok=True)
e4.measure(1234, "E5", folder=e5.OUT / "1234", out=e6.OUT, cache=e6.CACHE)
PYTHON
else
    python -m scripts.semantic_overlap.descriptor_eval.e6
fi
