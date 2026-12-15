#!/usr/bin/env bash
# Collect completed runs. Rerunning after the last job finishes is safe.
set -euo pipefail
stage=${1:?Marvin staging directory}
smoke=${2:?Marvin smoke job ID}
[[ $stage =~ ^/lustre/scratch/data/s23ahigu_hpc-echomatch/semantic-pilot-v1/e7-e8-dino-[a-zA-Z0-9]+$ && $smoke =~ ^[0-9]+$ ]]
export RSYNC_RSH="ssh -o BatchMode=yes ${MARVIN_SOCKET:+-S $MARVIN_SOCKET}"
out=research-results/semantic-overlap/e7-e8-dino
raw=results/semantic_overlap/e7-e8-dino
mkdir -p "$out" "$raw"
rsync -a "marvin:$stage/training-jobs.tsv" "$out/"
for file in smoke.json initializations.json sampler-parity.json; do
    rsync -a "marvin:$stage/smoke-E8-$smoke/results/$file" "$out/"
done
while read -r arm seed job; do
    [[ $arm =~ ^E[78]$ && $seed =~ ^(42|1234|2027)$ && $job =~ ^[0-9]+$ ]]
    state=$($RSYNC_RSH -n marvin "sacct -nX -P -j '$job' -o State")
    case "$state" in
        COMPLETED) ;;
        RUNNING|PENDING|COMPLETING) echo "Skipping $arm $seed ($state)"; continue ;;
        *) echo "Unexpected state for $job: $state" >&2; exit 1 ;;
    esac
    dest="$raw/$arm/$seed"
    record="$out/$arm/$seed"
    mkdir -p "$dest" "$record"
    rsync -a "marvin:$stage/$arm-$job/results/" "$dest/"
    test -s "$dest/run.json"
    cp "$dest"/{config,run,curve,checkpoint-hashes,selected,validation-15200}.json "$record/"
    if [[ $arm = E8 ]]; then cp "$dest"/{supervision-hashes,aux-exposures}.json "$record/"; fi
    gzip -nc "$dest/training-loss.csv" > "$record/training-loss.csv.gz"
done < "$out/training-jobs.tsv"
