# E4 experimental protocol

E4 tests whether a finer semantic ranking improves overlap generalization or correspondence relative to E3's coarse graph ranking. The archived training prompt requested seed 1234. The current experiment extends exactly that arm to all three matched seeds (1234, 42, 2027). The three original E2 and three E3 training runs are reused.

## Frozen refinement

Commit `aa99244` preserves the supplied prompts, raw names, canonical names, preparation script, review-gallery generator, per-region provenance, global text table and all 95 original exports. The [file digests](frozen-inputs.json) identify the exact inputs used. The pinned encoder revision is `454d76372c2cf5eb48fa0d871fd0534481484d97`. The [export summary](archives/summary.json) records the six word-order aliases, normalized 512-dimensional embeddings and repeat-encoding check. The names derive from original annotation descriptions; their independent review runs outside the experiment.

For every mesh, the audit checks the original annotation archive hash, original vertex region assignment, E3 anatomical IDs, bitwise eligibility parity, canonical-name uniqueness, pooled membership and equality of each embedding to the frozen global table. Only vertices selected by E3’s eligibility mask participate in the auxiliary objective. The 44 extra pairs carry BCE alone. BCE still uses all vertices of both endpoints on every update.

Each eligible canonical name is one target group. Its mass is the sum of exponentiated feature similarities over all eligible vertices with that name. The ordering between different names uses cosine distance between their frozen FG-CLIP embeddings. The denominator retains groups with text similarity at most the reference similarity plus the existing tolerance of 1e-6. Both directions receive equal weight. A singleton direction produces zero. An empty endpoint produces a differentiable zero auxiliary. Descriptors come from before pair cross-attention. Temperature is 0.1 and the auxiliary coefficient is 0.1.

## Training and selection

The [replication protocol](../anatomical-repeats/protocol.md) specifies the frozen 94-pair fitting population, including 50 annotated pairs, and the nine validation pairs from five separate identities. Each job uses the original network, one naturally sampled pair per update, AdamW and the same learning-rate step at 7,600 updates. The fixed 15,200-update endpoint is primary. Validation occurs at initialization, every 500 updates and the endpoint. The earliest maximum-IoU and minimum-BCE checkpoints are saved separately. Their reported validation values include selection optimism. The report verifies same-seed initial-state digests, full sample-order digests, per-pair exposure counts and manifest hashes against both previous arms. The fine-name loss and the original graph-based loss are separately logged. E4's weighted auxiliary gradient diagnostics refer to the fine-name objective.

The independent [numeric smoke](numeric-smoke.json) covers pooling, tied distances, singleton directions, empty endpoints, finite gradients and agreement with an explicit unchunked exponential-mass calculation. The [Marvin real-data smoke](smoke.json) loaded all splits and tested informative, empty and unannotated real pairs through the optimizer. It also checked that stripping all supervision metadata preserved inference outputs. Job 29611683 completed before the three training submissions. The executed runner and loss are preserved in commit `3114a77`. Seed 1234 used job 29611723, seed 42 used 29611724, and seed 2027 used 29611725. Scratch directory `/lustre/scratch/data/s23ahigu_hpc-echomatch/semantic-pilot-v1/e4-KaTELm` contains the isolated code and outputs.

## Reproduction

From the repository root with the documented Marvin environment, stage the same code directories and frozen training manifests as in the [original experiment](../anatomical-expanded-15200/protocol.md). Include `scripts/semantic_overlap/e4_inputs.py`, the expansion's `coverage.json`, and this directory's `archives/` and `refinement/` trees at their repository-relative paths. Locally run the checks in the existing shape-matching Python environment.

```bash
python -m scripts.semantic_overlap.e4_inputs
python -m scripts.semantic_overlap.e4_numeric_smoke
```

From the remote scratch directory containing the staged `code/` tree, run

```bash
sbatch --wait --time=00:10:00 code/scripts/semantic_overlap/expanded_rnc.sbatch smoke-E4 &&
for seed in 1234 42 2027; do
  sbatch --job-name=E4-$seed code/scripts/semantic_overlap/expanded_rnc.sbatch E4 --seed "$seed" --save-selected
done
```

Save each E4 run's JSON in the seed-named directory here and binary checkpoints under `results/semantic_overlap/e4-fine-semantic/<seed>/`. The original checkpoints remain in the existing anatomical-expanded-15200 and anatomical-repeats results directories. To evaluate all nine fixed-budget descriptors and regenerate the statistics, reuse the 18 validated geometry, DINO and operator caches and the area-normalized geodesic matrices from the [previous correspondence evaluation](../anatomical-descriptors/protocol.md).

```bash
python -m scripts.semantic_overlap.descriptor_eval.e4 --heatmaps
python -m scripts.semantic_overlap.descriptor_eval.report_e4
```

All nine checkpoints use the same local CPU evaluation, pre-attention features, double-precision L2 normalization, full target candidates and deterministic vertex-index tie breaking. Both frozen pointwise map directions are scored on the same 13,594 mapped source vertices. Error is target mesh edge geodesic distance divided by square root of target surface area. The six Recall@K budgets use ceiling-rounded fractions of target vertex count. Source queries are weighted equally within each seed; seeds have equal weight in the final statistics. The four source queries, ground-truth vertices, plotting view and cosine scale are held fixed across arms and seeds.

The review generator is preserved verbatim in [refinement/build_e4_review.py](refinement/build_e4_review.py). It reads the originally prepared `results/semantic_overlap/e4-fine-v1/` export and existing visual assets. Run the following in a fresh output directory to rebuild the gallery.

```bash
python research-results/semantic-overlap/e4-fine-semantic/refinement/build_e4_review.py --out results/semantic_overlap/e4-review-copy
```
