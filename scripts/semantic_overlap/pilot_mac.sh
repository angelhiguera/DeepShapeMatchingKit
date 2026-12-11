#!/bin/bash
set -eo pipefail
stage=${1:?Use prepare, export or audit}
shift
run=${SEMANTIC_RUN:-results/semantic_overlap}
pilot=${PILOT_DIR:-$run/pilot}
python=${RENDER_PYTHON:-$HOME/shape-rendering/.venv/bin/python}
if [[ "$stage" == export ]]; then
    python=${ENCODER_PYTHON:-$run/encoder-env/bin/python}
    export HF_HOME=${HF_HOME:-$PWD/$run/fgclip} HF_HUB_OFFLINE=1
fi
exec "$python" scripts/semantic_overlap/local_batch.py "$stage" \
    --manifest "${MANIFEST:-docs/research-protocols/manifests/partialsmal-pilot.json}" \
    --bundles "$pilot/bundles" --work "$pilot/local" --reviews "$pilot/reviews" \
    --annotations "$pilot/annotations" "$@"
