# Five-pair overlap learning at 1,000 updates

The [50-update pilot](../../../../docs/research-protocols/anatomical-overlap-rnc.md) left both arms predicting background everywhere at the fixed 0.5 threshold. This diagnostic asks whether more optimization fits the ten training masks and whether the anatomical loss improves the topology of descriptor group masses. All measurements use the same five training pairs.

## Results at the fixed 1,000-update endpoint

Both models learned the training masks. E0 reached IoU above 0.90 at the 550-update evaluation and E1 at 700. E0 had higher IoU at 18 of 20 post-update evaluations, with one tie at update 50 and one E1 lead at 850. E1 had higher strict anatomical agreement at every post-update evaluation. At this seed and auxiliary weight, E1 learned the intended anatomical ordering but fit overlap more slowly and ended 3.38 IoU percentage points below E0. This training-only comparison measures fit to the five pairs. Generalization remains unmeasured.

| Training metric | E0 · BCE | E1 · BCE + 0.1 × RnC |
|---|---:|---:|
| BCE | 0.020010 | 0.073172 |
| IoU | 0.969300 | 0.935520 |
| Balanced accuracy | 0.984522 | 0.971077 |
| Precision | 0.988221 | 0.985248 |
| Recall | 0.980154 | 0.948971 |
| AUROC | 0.999511 | 0.998264 |
| Average precision | 0.998652 | 0.996966 |
| Predicted positive fraction | 0.436783 | 0.421198 |
| Probability on positives, mean ± SD | 0.9820 ± 0.0872 | 0.9243 ± 0.1743 |
| Probability on negatives, mean ± SD | 0.0108 ± 0.0699 | 0.0109 ± 0.0676 |
| Anatomical RnC | 2.16039 | 0.26872 |
| Strict anatomical agreement | 19,104 / 37,067 (51.54%) | 35,396 / 37,067 (95.49%) |
| BCE extractor gradient norm | 3.3116 | 177.7596 |
| 0.1 × RnC extractor gradient norm | 8.3703 | 0.9092 |
| Extractor gradient cosine | −0.6310 | −0.2821 |

At initialization, both arms respected 50.57% of strict comparisons. The endpoint difference was 43.95 percentage points. The lower overlap recall in E1 coincided with lower and more dispersed probabilities on ground-truth positives. Its mean probability on negatives was close to E0's. E1's two gradient vectors had negative cosine at 10 of 20 post-update evaluations, including the endpoint. Their alignment varied during training, so the endpoint cosine alone is insufficient to explain the overlap gap.

![Overlap, anatomical ranking and gradient learning curves](learning-curves.png)

Marvin jobs 29602637 (E0, 2 min 25 s) and 29602638 (E1, 2 min 41 s) both exited successfully. The initial parameter digests match, the sampled pair sequence matches an independent replay of all 200 epochs, and both downloaded checkpoints contain finite network weights and all AdamW parameter counters at update 1,000. The original 50-update artifacts remain available. No official test evaluation was run.

## Control and measurements

E0 optimizes BCE. E1 optimizes BCE + 0.1 × symmetric anatomical RnC at temperature 0.1. Both use a fresh seed-1234 network, the original loader and epoch sampler, AdamW, the same clipping and the same frozen subset. Five updates per epoch over 200 epochs give 1,000 updates. The common configuration explicitly replaces StepLR with the repository's `none` scheduler (constant LambdaLR). The runner checks each optimizer parameter group's learning rate against 0.001 before every update and verifies the AdamW state counters at the endpoint.

Evaluate in deterministic evaluation mode before fitting and after each block of 50 updates. The three averaging conventions correspond to the unit of measurement.

- **Overlap.** BCE, IoU, balanced accuracy, precision, recall, AUROC, average precision and predicted positive fraction are macro-averaged over the ten directional masks. Thresholded predictions use logit > 0. AUROC and average precision use continuous logits. The positive and negative probability distributions pool vertices within each ground-truth class across all ten masks, with population standard deviations. The optimum constant probability under macro BCE is 0.43747515, giving BCE 0.68530796.
- **Anatomy.** RnC is the unweighted mean of the five existing symmetric pair losses for each arm. Strict agreement counts every eligible anchor and distinct target-category pair for which the graph distance differs. A hit requires strictly larger summed exponential mass for the closer category. Equal distances are excluded, and equal masses across unequal distances receive zero credit. A source category with one available target contributes zero comparisons. The frozen inventory independently yields 37,067 comparisons across the ten directions.
- **Gradients.** On each fixed evaluation pass, differentiate macro BCE and 0.1 × RnC separately with respect to the same extractor parameters. Average each gradient vector over the five pairs before taking its norm or computing their cosine similarity. These are pre-clipping gradients of the full subset with dropout disabled. The E0 RnC gradient is a diagnostic of what anatomical supervision would have contributed at those weights. The monitor uses `autograd.grad` and restores training mode and RNG state. Only the configured training objective reaches the optimizer.

The complete per-interval tables are [E0 curve](E0/curve.csv) and [E1 curve](E1/curve.csv). Run manifests identify the fresh initialization, sampled pair order, subset, observed learning rates and final checkpoint hashes. [E0 run](E0/run.json) · [E1 run](E1/run.json)

## Reproduction on Marvin

From the repository root in Bash with an authenticated SSH control session, stage the files in a fresh directory. Each SLURM job creates its own train-only data view and output directory. Both arms use the existing Marvin environment.

```bash
ctl=/tmp/marvin-coarse-angel
export RSYNC_RSH="ssh -S $ctl -o BatchMode=yes"
scratch=$(ssh -S "$ctl" marvin 'mktemp -d /lustre/scratch/data/s23ahigu_hpc-echomatch/semantic-pilot-v1/anatomical-1000-XXXXXX')
rsync -arR --ignore-existing --exclude=__pycache__ --exclude=.DS_Store \
  train.py datasets/ losses/ metrics/ models/ networks/ utils/ options/semantic_overlap/train/ \
  scripts/semantic_overlap/{anatomy.py,anatomical_diagnostic.py,anatomical_pilot.sbatch} \
  research-results/semantic-overlap/anatomical-rnc/subset/ "marvin:$scratch/code/"
for arm in E0 E1; do
  ssh -S "$ctl" marvin "cd '$scratch' && sbatch --parsable code/scripts/semantic_overlap/anatomical_pilot.sbatch diagnostic_$arm"
done
```

Per-job outputs are under `$scratch/run-<job>/diagnostic/`, including a loadable step-1000 checkpoint with weights, optimizer state and scheduler state. To regenerate the figure from the committed CSVs, run

```bash
results/semantic_overlap/encoder-env/bin/python scripts/semantic_overlap/plot_anatomical_diagnostic.py \
  research-results/semantic-overlap/anatomical-rnc/controlled-1000
```
