# Extending the E2 and E5 training budget

Six runs start at update zero using the existing expanded PartialSMAL trainer, frozen 94 fitting pairs, nine reserved validation pairs and seeds 1234, 42 and 2027. E2 uses BCE. E5 adds full anatomical RnC at weight 0.1. The input feature caches, architecture, AdamW settings, sampler, seeded initialization, dropout and batch size are inherited from the 15,200-update experiments. Each run uses a single NVIDIA A40 in the historical Marvin environment. [E2 protocol](../anatomical-repeats/protocol.md) · [E5 protocol](../e5-full-anatomical/protocol.md)

| Optimizer updates (inclusive) | Learning rate applied |
| --- | ---: |
| 1–7,600 | 0.001 |
| 7,601–15,200 | 0.0005 |
| 15,201–22,800 | 0.00025 |
| 22,801–30,000 | 0.000125 |

StepLR advances immediately after every optimizer update. Each run saves its full training state every 2,500 updates and at 15,200. The checkpoint's stored learning rate applies to the *next* update. Validation runs at initialization, every 500 updates, and at 15,200. The archive comparison uses the original observations through 15,200, including the E5 full-fitting diagnostic at that endpoint. Later updates continue from the same in-memory state. The original seed-1234 E2 run saved periodic checkpoints only. The other five runs also retain validation-selected checkpoints.

## Running and scoring

From a fresh Marvin staging directory containing the repository under `code/`, use the existing SLURM wrapper. This retains the original training-data path and creates a new output directory per job.

```bash
for seed in 1234 42 2027; do
  for arm in E2 E5; do
    selected=()
    if [[ $arm == E5 || $seed != 1234 ]]; then selected+=(--save-selected); fi
    sbatch --job-name="long-$arm-$seed" --time=01:20:00 \
      code/scripts/semantic_overlap/expanded_rnc.sbatch \
      "$arm" --seed "$seed" --updates 30000 "${selected[@]}"
  done
done
```

For local reproduction, place each run's checkpoint files under `results/semantic_overlap/e2-e5-30000/<arm>/<seed>/` and its JSON receipts in the corresponding directory beside this protocol. The existing archived checkpoints and reserved-validation caches must also be present. Run from the repository root in the shape-matching environment.

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 MPLBACKEND=Agg \
  python -m scripts.semantic_overlap.descriptor_eval.extended
```

Recall@10% uses the original pre-attention descriptors and unrestricted cosine ranking. A query succeeds when its mapped target vertex ranks among the first ceil(10% of target vertices). Both directions of all nine reserved pairs contribute, with equal weight per mapped source vertex (13,594 queries). The curve shows the mean and sample SD of three seeds evaluated on those same pairs. [Original validation scoring protocol](../descriptor-training-progress/protocol.md)
