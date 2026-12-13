# Matched-seed repeats

The fixed 15,200-update endpoint is the primary comparison. The protocol is the [original E2/E3 experiment](../anatomical-expanded-15200/protocol.md), including the exact frozen annotation arrays, category-pooled summed masses, batch size, AdamW settings, update-based learning rate and evaluation schedule. Each repeat starts from a fresh initialization. The new flags set the global seed and record both validation extrema. Ties keep the earliest measurement. Selection considers initialization, each 500-update measurement and the fixed endpoint. Selection uses held-out validation IoU or BCE and saves full training states under separate names. The original seed’s retrospective rows are identifiable in the selected results.

Use the original staging procedure in a fresh Marvin scratch directory with the updated runner and SLURM script. From the directory containing the staged `code/` tree on Marvin, run

```bash
for seed in 42 2027; do
  for arm in E2 E3; do
    sbatch --job-name="$arm-$seed" code/scripts/semantic_overlap/expanded_rnc.sbatch \
      "$arm" --seed "$seed" --save-selected
  done
done
```

The dedicated run directory was `/lustre/scratch/data/s23ahigu_hpc-echomatch/semantic-pilot-v1/rnc-repeat-mBF4TO`. The four job IDs in submission order were 29609376, 29609377, 29609378 and 29609379. Each arm writes per-step validation data, two selected checkpoint files, six periodic checkpoints, a final checkpoint, curve data and hashes into its own job directory. Locally, each new seed and arm has its own evidence directory. Seed 1234 reuses the original evidence directly. From the repository root, regenerate the paired tables and figure with

```bash
python -m scripts.semantic_overlap.descriptor_eval.report_seeds
```

Each dispersion value is a sample standard deviation over the three seeds. Paired improvement is E3 minus E2 within seed. Lower BCE and anatomical RnC indicate improvement, and predicted positive fraction describes the model's output prevalence. Scalar overlap metrics weight directional masks equally. Strict ranking pools applicable comparisons. Gradient probes at updates 0, 7,500 and 15,200 are feature-extractor gradients of the split-mean losses in evaluation mode.
