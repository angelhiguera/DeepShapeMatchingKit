# E5 protocol

The primary comparison uses the fixed 15,200-update endpoint, with seeds 1234, 42 and 2027 paired across E2, E3, E4 and E5. Training starts from scratch. E5 changes E3 by supplying anatomical IDs on the 44 formerly unannotated fitting pairs. The data still contain 94 undirected BCE pairs from 24 fitting identities and nine validation pairs from five reserved identities, drawn from the official training inventory. The original 50-pair diagnostic remains separate. [Full annotation coverage](../anatomical-expansion-v2/README.md) · [E3 protocol](../anatomical-expanded-15200/protocol.md) · [Seed repeats](../anatomical-repeats/protocol.md)

The network, initialization, AdamW parameters, epoch-indexed sampler and optimizer-update schedule are inherited from E3. The learning rate is 0.001 through update 7,600 and 0.0005 thereafter. Each update averages the directional BCE losses. The unchanged symmetric anatomical loss pools vertices of identically labelled regions, sums exponentiated similarities within target categories, ranks on the frozen seven-node graph and retains tied distances in the denominator. Temperature and auxiliary weight are both 0.1. All 94 samples enable the auxiliary computation, including empty and trivial cases. Per-pair counters record measured positive and zero loss, exposures of pairs providing ordinal or tie-only signal, direction exposures containing tie-only anchors, and the number of such anchor exposures.

Validation and the common 50-pair diagnostic run before training, every 500 updates and at 15,200. Gradient probes run at 0, 7,500 and the fixed endpoint. Earliest maximum validation IoU and minimum validation BCE are retained separately, in addition to the 2,500-update checkpoints and fixed endpoint. Selection uses the same nine pairs as measurement, so selected values can be optimistic. The full 94-pair diagnostic at the fixed endpoint uses E5's frozen anatomical arrays for all four arms. It weights masks equally for scalar overlap and graph loss, and pools ordered comparisons for strict ranking. Gradients for the full-set auxiliary diagnostic refer to anatomical loss for every arm.

Marvin used a fresh scratch directory at `/lustre/scratch/data/s23ahigu_hpc-echomatch/semantic-pilot-v1/e5-full-NoahPA`. Seven local anatomical loss tests passed. Real-data job 29612853 loaded all 94 fitting and nine validation pairs, checked an original and a newly informative pair through optimization, checked zero loss and zero auxiliary gradient on an empty pair, and verified invariant inference outputs with supervision fields removed. The three dedicated A40 jobs are 29612871 (1234), 29612872 (42) and 29612873 (2027). Each job has isolated output and cache directories. Each checks initial-network SHA-256 against its historical seed before training. Final checks compare the complete sample-order digest, per-pair exposure counts, original manifests and optimizer update count. [Real-data smoke receipt](smoke.json)

## Reproduction

Stage the modules and manifests listed in the E3 protocol in a new scratch directory with the same `code/` layout. Include `scripts/semantic_overlap/e5_controls.py`, v2's `vertices/` and `pair-supervision.json`, and the nine original E2/E3/E4 `run.json` receipts at their repository-relative paths. The original checkpoint paths in those receipts must be accessible for the post-training full-fitting baseline evaluation. Only the train directory is used.

```bash
sbatch --wait --time=00:07:00 code/scripts/semantic_overlap/expanded_rnc.sbatch smoke-E5
for seed in 1234 42 2027; do
  sbatch --job-name="E5-$seed" --time=00:40:00 code/scripts/semantic_overlap/expanded_rnc.sbatch E5 --seed "$seed" --save-selected
done
```

Save the run, config, curve, endpoint directional rows, exposure, reference-evaluation and checkpoint receipts in a seed-named directory here. Store the checkpoint binaries under the corresponding ignored `results/semantic_overlap/e5-full-anatomical/<seed>/` directory. The descriptor evaluator uses the existing 18 validation feature/operator caches, target-area-normalized edge geodesics and four frozen visual anchors. It evaluates unrestricted pre-attention nearest neighbors for the same 13,594 mapped queries in both directions. Each query has equal weight within a seed. Recall@K uses ceil-rounded 1%, 5%, 10%, 25%, 50% and 100% of target vertices with stable vertex-index tie breaking. Overlap, graph metrics and descriptor endpoints are summarized by seed, mean, sample SD and within-seed E5-minus-baseline differences. Three seeds on nine fixed pairs measure seed variation, with limited evidence about performance on other identities.

```bash
python -m scripts.semantic_overlap.descriptor_eval.e5
python -m scripts.semantic_overlap.descriptor_eval.report_e5
```
