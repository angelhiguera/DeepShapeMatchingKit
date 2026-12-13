# Held-out PartialSMAL overlap at step 1,000

Anatomical RnC improved anatomical ordering on the five training pairs, but that gain did not translate into higher mean overlap IoU on the official held-out set. E1 scored **0.2253**, down **0.0255** from E0's **0.2508**. E1 labeled fewer vertices as overlapping and lost 4.61 percentage points of recall. Its precision, BCE and average precision improved. Both checkpoints had much higher IoU on their training pairs (E0 0.9693, E1 0.9355). The comparison covers one training seed and one fixed budget. [Training diagnostic](../controlled-1000/README.md)

## Official evaluation

The models used the same batch-size-one official test loader, in evaluation mode, with the frozen step-1,000 weights. The evaluator checked both SHA-256 digests before and after inference, loaded network parameters strictly and used the existing threshold of probability >0.5 (logit >0). AUROC and average precision use continuous logits within each mask. All masks contain both classes. The checkpoint, threshold and hyperparameters were fixed before this comparison. Marvin A40 inference job `29602708` completed in 30 seconds. [Evaluation manifest](evaluation.json)

| Macro mean over directional masks | E0 · BCE | E1 · BCE + anatomical RnC | E1 − E0 |
|---|---:|---:|---:|
| IoU | 0.2508 | 0.2253 | −0.0255 |
| Balanced accuracy | 0.5341 | 0.5252 | −0.0089 |
| Precision | 0.5468 | 0.5609 | +0.0142 |
| Recall | 0.3436 | 0.2975 | −0.0461 |
| BCE | 4.6038 | 2.8980 | −1.7058 |
| AUROC | 0.5496 | 0.5452 | −0.0044 |
| Average precision | 0.5662 | 0.5744 | +0.0082 |
| Ground-truth positive fraction | 0.4804 | 0.4804 | 0.0000 |
| Predicted positive fraction | 0.2921 | 0.2592 | −0.0329 |

The 100 directional map files each produce two mask instances. Reversing the loader entry evaluates the same source–partner mask again. The 200 instances reduce to 100 unique directional masks and 50 undirected pairs. The repeated appearances had identical ground truth and a maximum absolute logit difference of zero for both models. Consequently, the official instance macro means equal the unique-mask means for all reported metrics. Each direction has equal weight regardless of vertex count. Some meshes and underlying animal identities occur in more than one pair, so the counts below are descriptive. [Per-mask metrics, fractions and counts](masks.csv) · [Loader-instance audit](instances.csv) · [Full-precision summaries](summary.json)

## Paired IoU changes

For a pair, average its two directional IoUs, then subtract E0 from E1. **20 pairs improved, 30 degraded, and zero tied**. At mask level, 45 improved and 55 degraded. The mean mask change was −0.0255, the median was −0.0298 and the population standard deviation was 0.1618. The middle half ran from −0.1161 to +0.0634. The 10th and 90th percentiles were −0.2129 and +0.1474, and the full range was −0.4555 to +0.4733. [All 50 pair differences](pairs.csv)

![Distribution of E1 minus E0 held-out IoU across 100 unique directional masks](mask-iou-differences.png)

## Ground-truth overlap bands

Each unique direction is grouped by its own fraction of GT-positive vertices. The two directions of one pair can fall in different bands. The mean IoU loss was largest in the highest-overlap band. The 50–75% band had a small mean gain. [All metrics by band](overlap-bands.csv)

| Ground-truth overlap | Masks | E0 IoU | E1 IoU | Δ IoU | E0 recall | E1 recall |
|---|---:|---:|---:|---:|---:|---:|
| 0–<25% | 18 | 0.1718 | 0.1330 | −0.0388 | 0.3188 | 0.2004 |
| 25–<50% | 37 | 0.3046 | 0.2748 | −0.0297 | 0.4404 | 0.3875 |
| 50–<75% | 31 | 0.2313 | 0.2389 | +0.0076 | 0.2733 | 0.2875 |
| 75–100% | 14 | 0.2535 | 0.1830 | −0.0705 | 0.2751 | 0.2066 |

## Extreme cases

The figures use the signed difference in IoU as the selection rule. Each row colors the source mesh for its named partner. Ground truth and both predictions share the same camera. Face colors average the three vertex colors for display, while all metrics use the original vertices.

**Largest pair gain.** For cougar 04 and horse 02, pair IoU rose from 0.4119 to 0.6787 (+0.2668). E1 recovered overlap that E0 missed in both directions. The cougar mask improved by 0.359 and the horse mask by 0.174.

![Both directions of the largest pair improvement](pair-improvement.png)

**Largest pair loss.** For cougar 02 and hippo 03, pair IoU fell from 0.3942 to 0.1012 (−0.2930). The cougar mask fell from 0.657 to 0.201, and E1 missed almost all overlap on the hippo mask (IoU 0.001).

![Both directions of the largest pair degradation](pair-degradation.png)

The largest individual mask gain was hippo 02 against horse 01, from 0.023 to 0.497 (+0.473). The largest individual mask loss was the cougar 02 direction above. [Directional mask extremes](mask-extremes.png)

## Reproduction

From the repository root in Bash with an authenticated Marvin control session, use the checkpoint paths in the committed run manifests and a fresh scratch directory.

```bash
ctl=/tmp/marvin-coarse-angel
export RSYNC_RSH="ssh -S $ctl -o BatchMode=yes"
scratch=$(ssh -S "$ctl" marvin 'mktemp -d /lustre/scratch/data/s23ahigu_hpc-echomatch/semantic-pilot-v1/anatomical-test1000-XXXXXX')
rsync -arR --ignore-existing --exclude=__pycache__ --exclude=.DS_Store \
  datasets/ losses/ metrics/ models/ networks/ utils/ options/semantic_overlap/test/ \
  scripts/semantic_overlap/{anatomy.py,anatomical_heldout.py,anatomical_pilot.sbatch} \
  research-results/semantic-overlap/anatomical-rnc/controlled-1000/{E0,E1}/run.json "marvin:$scratch/code/"
job=$(ssh -S "$ctl" marvin "cd '$scratch' && sbatch --parsable code/scripts/semantic_overlap/anatomical_pilot.sbatch heldout_1000")
# After SLURM reports COMPLETED, collect raw predictions and render to a fresh directory.
local_run=$(mktemp -d)
rsync -a "marvin:$scratch/run-$job/heldout/" "$local_run/raw/"
python scripts/semantic_overlap/summarize_heldout.py "$local_run/raw" "$local_run/report"
```

Local summarization uses NumPy, pandas and Matplotlib. The reproducible rendering inputs for the recorded job are also in the ignored local directory `results/semantic_overlap/heldout-1000/vertices/`.
