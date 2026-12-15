#!/usr/bin/env bash
# Run from a fresh staged Marvin directory, after smoke-E8 succeeds.
set -euo pipefail
smoke=${1:?successful smoke job ID}
[[ $smoke =~ ^[0-9]+$ ]]
receipt="$PWD/smoke-E8-$smoke/results/smoke.json"
test -s "$receipt"
test "$(sacct -X -n -P -j "$smoke" -o State)" = COMPLETED
jobs="training-jobs.tsv"
touch "$jobs"
for seed in 1234 42 2027; do
    for arm in E7 E8; do
        if awk -v a="$arm" -v s="$seed" '$1==a && $2==s {seen=1} END{exit !seen}' "$jobs"; then
            continue
        fi
        job=$(sbatch --parsable --dependency="afterok:$smoke" --kill-on-invalid-dep=yes \
              --job-name="$arm-$seed" --time=01:00:00 code/scripts/semantic_overlap/expanded_rnc.sbatch \
              "$arm" --seed "$seed" --save-selected --smoke-receipt "$receipt")
        printf '%s\t%s\t%s\n' "$arm" "$seed" "$job" | tee -a "$jobs"
    done
done
