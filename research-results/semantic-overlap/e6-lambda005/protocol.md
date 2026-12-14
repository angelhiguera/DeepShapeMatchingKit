# E6 anatomical loss weight comparison

E6 trains from scratch with the same 94 fitting pairs, anatomical eligibility rules and nine validation pairs as E5. The objective is the mean directional overlap BCE plus 0.05 times the symmetric anatomical RnC loss. E5 used 0.1. Both use temperature 0.1. The weighted auxiliary-gradient diagnostic uses the weight of the corresponding run.

The primary comparison uses update 15,200 for seeds 1234, 42 and 2027, paired with the original E5 runs. Initialization, sampling, architecture, optimizer, learning-rate schedule, evaluation cadence and checkpoint selection follow E5. The original 50-pair diagnostic and the full 94-pair fitting diagnostic are evaluated separately. [E5 protocol](../e5-full-anatomical/protocol.md) · [Frozen annotations](../anatomical-expansion-v2/README.md)

## Jobs and verification

Marvin scratch is `/lustre/scratch/data/s23ahigu_hpc-echomatch/semantic-pilot-v1/e6-lambda005-4u3mM7`. The real-data smoke run checked eligible original and additional pairs, an empty pair, inference inputs, and the 0.05 scaling of the anatomical gradient. Seven anatomical loss unit tests passed. [Smoke receipt](smoke.json)

| Job | Purpose |
| --- | --- |
| 29613927 | Real-data smoke |
| 29613928 | E6 seed 1234 |
| 29613929 | E6 seed 42 |
| 29613930 | E6 seed 2027 |
| 29614191 | CPU validation-cache preparation and E5 scoring preflight |
| 29614192 | Paired E5 and E6 endpoint comparison |

The first scoring preflight exited during the Open3D import because the CPU environment lacked X11. The dependent comparison was cancelled before it ran. The replacement scoring jobs load the matching X11 and Mesa modules. Training ran independently.

Each training job requires smoke success. The CPU comparison requires all three successful training runs and the scoring preflight. It checks full training configurations after removing the weight and job-specific paths, initialization and sample-order digests, per-pair exposure counts, supervision manifests and checkpoint states. It compares pre-update validation outputs, including the two-to-one ratio of weighted gradient norms. Positive and zero-loss exposures are read from the training runs.

The descriptor evaluator scores both weights on the same CPU backend with the same frozen validation features, maps, distance computation and four visual anchors as E5. Geodesic error and Recall@K weight each of the 13,594 mapped queries equally. Metrics are reported per seed and as means and sample standard deviations across seeds, alongside within-seed E6-minus-E5 differences. The validation set has five identities and the paired variation describes seed sensitivity on these fixed pairs.

Before training update one, all three E6 validation BCE gradient norms matched E5 and the ratio of weighted anatomical gradient norms was exactly 0.5. The recorded training configurations differed only in the anatomical weight and the run-specific data/output paths. All 54 validation cache files matched the archived E5 SHA-256 digests, including the 18 regenerated geodesic matrices. The CPU preflight reproduced the archived E5 seed-1234 geodesic error, exact nearest-neighbor accuracy and every recall budget exactly in all 18 directions. [Scoring preflight](scoring-preflight.json) · [Frozen cache digests](validation-cache.sha256)

## Reproduction

Stage an isolated copy of the E5 inputs, with the current `expanded_rnc.py`. From the submission directory run the following commands.

```bash
smoke=$(sbatch --parsable --time=00:07:00 code/scripts/semantic_overlap/expanded_rnc.sbatch smoke-E6)
for seed in 1234 42 2027; do
  sbatch --dependency=afterok:"$smoke" --kill-on-invalid-dep=yes --job-name="E6-$seed" \
    --time=00:40:00 code/scripts/semantic_overlap/expanded_rnc.sbatch E6 --seed "$seed" --save-selected
done
```

For scoring, expose each arm's receipts at `research-results/semantic-overlap/{e5-full-anatomical,e6-lambda005}/<seed>` and its checkpoint binaries at the matching path under `results/semantic_overlap`. Use the validation-only feature caches and training shapes and maps in the E5 scorer layout. To regenerate geodesic caches, run `python -c 'from scripts.semantic_overlap.descriptor_eval.score import distances; distances()'` with the `descriptor-eval/dist` directory present. Run `python -m scripts.semantic_overlap.descriptor_eval.e6` from the code root or submit `code/scripts/semantic_overlap/descriptor_eval/e6.sbatch` from the staging directory. The report, per-seed endpoints, checkpoint checks and similarity heatmaps are written under `research-results/semantic-overlap/e6-lambda005`.
