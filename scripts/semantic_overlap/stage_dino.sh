#!/usr/bin/env bash
# Run in the local repository root, with an authenticated Marvin SSH session.
set -euo pipefail
export RSYNC_RSH="ssh -o BatchMode=yes ${MARVIN_SOCKET:+-S $MARVIN_SOCKET}"
stage=${1:-$($RSYNC_RSH marvin 'mktemp -d /lustre/scratch/data/s23ahigu_hpc-echomatch/semantic-pilot-v1/e7-e8-dino-XXXXXX')}
[[ $stage =~ ^/lustre/scratch/data/s23ahigu_hpc-echomatch/semantic-pilot-v1/e7-e8-dino-[a-zA-Z0-9]+$ ]]
$RSYNC_RSH marvin "mkdir '$stage/code'"
list=$(mktemp)
trap 'rm -f "$list"' EXIT
base=research-results/semantic-overlap
git ls-files --cached --others --exclude-standard -- \
    'datasets/*.py' 'networks/*.py' 'losses/*.py' 'metrics/*.py' 'models/*.py' 'utils/*.py' \
    docs/research-protocols/manifests/partialsmal-pilot.json options/semantic_overlap/train/anatomical_e1.yaml \
    scripts/semantic_overlap/{expanded_rnc.py,expanded_rnc.sbatch,submit_dino.sh,e5_controls.py,anatomical_diagnostic.py,anatomy.py,dino_controls.py} \
    tests/{test_semantic_overlap_components,test_anatomical_rnc,test_dino_refinement}.py \
    "$base"/anatomical-expansion-v{1,2}/{manifest.json,pair-supervision.json,vertices} \
    "$base"/anatomical-expanded-15200/E2/run.json "$base"/anatomical-repeats/{42,2027}/E2/run.json \
    "$base"/e5-full-anatomical/{1234,42,2027}/{run.json,supervision-hashes.json} | sort -u > "$list"
rsync -a --files-from="$list" ./ "marvin:$stage/code/"
printf '%s\n' "$stage"
