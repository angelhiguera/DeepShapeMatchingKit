# Anatomical Rank-n-Contrast for partial shape overlap

## Canonical visual annotation instructions

Future native anatomical annotation runs use the [verbatim visual annotation prompt](../../research-results/semantic-overlap/anatomical-expansion-v2/annotation-prompt.md). The [recovery receipt](../../research-results/semantic-overlap/anatomical-expansion-v2/prompt-provenance.json) identifies the original source and the Astra High configuration. To verify the prompt bytes, run `shasum -a 256 -c annotation-prompt.sha256` in the prompt directory.

Does ranking pre-attention vertex descriptors by anatomical proximity help a pair-conditioned overlap predictor learn from five PartialSMAL training pairs? E0 trains the existing overlap network with BCE. E1 adds a graph-ranked auxiliary loss during fitting. Both use the same DINO inputs, DiffusionNet extractor, attention head and two directional overlap masks. This pilot measures feasibility and early learning dynamics on a small training set.

## Frozen supervision

The input is the thirteen-mesh visual pilot at `f314e14`. For each OFF, the exporter verifies the mesh hash, triangle indices and vertex ordering against its PartField PLY. It checks annotation, metadata and face-label hashes, then applies the existing incident-face area vote on the PLY, as in the frozen coverage analysis. Ties in this vote select the smaller original region ID. Each archive contains the geometric winner and a separate anatomical ID. A high-confidence single-category region with a valid primary and at least one cited, geometrically qualified view supplies its primary ID. All other vertices have anatomical ID −1 and retain their BCE targets. Wolf region 860 remains unknown, including its 344 vertices. [Frozen annotations and visibility discrepancy](../../research-results/semantic-overlap/anatomical-model/README.md)

An undirected unit-edge graph connects head–neck, neck–torso, torso–hindquarters, hindquarters–tail, torso–foreleg and hindquarters–hind leg. Entries below count anatomical graph edges. They express topological proximity and have no surface-length units.

| ID and category | Head | Neck | Torso | Hindquarters | Foreleg | Hind leg | Tail |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 head | 0 | 1 | 2 | 3 | 3 | 4 | 4 |
| 1 neck | 1 | 0 | 1 | 2 | 2 | 3 | 3 |
| 2 torso | 2 | 1 | 0 | 1 | 1 | 2 | 2 |
| 3 hindquarters | 3 | 2 | 1 | 0 | 2 | 1 | 1 |
| 4 foreleg | 3 | 2 | 1 | 2 | 0 | 3 | 3 |
| 5 hind leg | 4 | 3 | 2 | 1 | 3 | 0 | 2 |
| 6 tail | 4 | 3 | 2 | 1 | 3 | 2 | 0 |

For eligible source vertex $i$ and distinct eligible target category $c$, let $G_c$ contain every eligible target vertex of that category, across all geometric regions. With normalized descriptors $f$ and temperature $T$, define

$$
M_c(i)=\sum_{j\in G_c}\exp(f_i^\top f_j/T), \qquad
L(i,c)=\log\sum_{b:\,d(a_i,b)\ge d(a_i,c)} M_b(i)-\log M_c(i).
$$

Average over eligible anchors and distinct target categories in each direction, then take the arithmetic mean of the two directions. The implementation uses chunked logsumexp. Summing vertex mass makes the objective sensitive to group size and mesh sampling density. Two foreleg regions contribute to one numerator. A hind-leg anchor can rank torso, foreleg and head at distances 2, 3 and 4 even when the target has no hind leg.

Distinct equidistant groups enter one another's denominators. A tie-only anchor can encourage equal category mass, with a nonzero loss even at equal mass. A singleton target category gives zero. Its direction keeps its half weight if the reverse direction is informative. If either endpoint has no eligible vertex, the auxiliary term and its gradients are zero and the BCE step proceeds.

## Five-pair inventory

Intersecting the train-map inventory with the thirteen annotated mesh names yields ten directed maps across five pairs. The parent loader enumerates each map as a sample and reads its reverse to obtain the second mask. For this pilot, both files are hash-checked and the lexicographically first orientation supplies the single sample. Each epoch therefore uses five optimizer steps and ten masks. The three other annotated meshes are archived and contribute zero steps. All thirteen contain 17,803 eligible vertices out of 33,938. [Per-mesh counts, map hashes, distance levels and directional fractions](../../research-results/semantic-overlap/anatomical-rnc/subset/manifest.json)

| First mesh | Second mesh | Shared eligible categories | First → second | Second → first |
|---|---|---|---|---|
| cuts_0_cow_02 | cuts_22_dog_05 | Hind leg, hindquarters | 1,767 ordinal | 1,578 ordinal |
| cuts_10_wolf_01 | cuts_18_fox_04 | None | 1,266 ordinal | 1,383 ordinal |
| cuts_11_lion_04 | cuts_8_fox_02 | None | 1,459 tie-only | 740 ordinal |
| cuts_12_cow_04 | cuts_7_dog_05 | None | 1,162 single target | 2,089 ordinal |
| cuts_13_cow_07 | cuts_21_dog_09 | None | 1,053 ordinal | 1,905 ordinal |

Across the ten masks, BCE covers 26,020 vertices. Of 14,402 eligible anchors, 11,781 (81.80%) see multiple distance levels, 1,459 (10.13%) see distinct categories at one distance, and 1,162 (8.07%) see one category. The manifest also gives fractions with all vertices as the denominator.

## Real-data smoke test

Before the GPU step, seven anatomical unit tests passed in the existing local PyTorch environment, including agreement with an independent float64 reference in both directions and equality of chunked gradients. Three legacy overlap tests passed there, and three earlier preprocessing tests passed in the VTK rendering environment. The hand example uses three equal-sized disconnected components with cosine similarities 1, 0 and −1 at temperature 1. The first two share foreleg and the third is head. For a hind-leg anchor the forward loss is $\tfrac12\log(1+e^{-1}/(e+1))$, including the zero term for head. Splitting the foreleg ID leaves this result invariant.

Marvin SLURM job `29602609` completed one disposable E1 optimizer update on an NVIDIA A40 using PyTorch 2.3.0+cu121. The training sample contains 4,858 BCE vertices and 2,649 eligible anchors. The fox's disconnected regions 750 and 756 formed one 973-vertex foreleg group. Wolf regions 266 and 1438 formed one 680-vertex hind-leg group. The two endpoints have no shared eligible category. [Measured smoke output and group membership](../../research-results/semantic-overlap/anatomical-rnc/smoke.json)

| Quantity at initialization | Measurement |
|---|---:|
| BCE | 0.693820 |
| Anatomical RnC | 0.960556 |
| BCE + 0.1 × RnC | 0.789876 |
| BCE extractor gradient norm | 0.047085 |
| Raw RnC extractor gradient norm | 2.387540 |
| Weighted RnC extractor gradient norm | 0.238754 |
| Synchronized instrumented step | 0.680 s |
| Peak allocated CUDA memory during the step | 232.0 MiB |
| SLURM elapsed time including startup and data access | 43 s |

Both losses reached the extractor. The weighted auxiliary norm was 5.07 times the BCE norm on this pair before combined-gradient clipping. The ratio measures magnitudes at initialization and gives no information about their alignment or eventual overlap accuracy. The combined backward pass produced finite gradients, AdamW changed extractor parameters, and removing anatomical IDs, correspondences and masks in evaluation mode reproduced the same descriptors and overlap logits.

The smoke job used four CPU slots and a 24 GiB host-memory request. For each controlled arm, request one A40, four CPU slots, 24 GiB host memory and a 20-minute allocation including final train and held-out evaluation. Extrapolating the one instrumented step gives roughly 34 seconds for 50 E1 optimizer steps alone. Dataset I/O, other mesh sizes, evaluation and queue time are outside that estimate. The two allocations would reserve up to 40 GPU-minutes in total.

## Controlled comparison

| Setting | E0 | E1 |
|---|---|---|
| Objective | Mean of two mask BCEs | Same BCE + 0.1 × anatomical RnC |
| Anatomical targets | Unused | Eligible training vertices only |
| Temperature and anchor chunk | — | 0.1 and 256 |
| Initialization and sampling | Seed 1234, fresh network, deterministic epoch sampler | Same |
| Budget | 10 epochs, 50 updates, batch size 1 | Same |
| Optimizer | AdamW, LR 0.001, betas (0.9, 0.99), weight decay 0.01, gradient clipping at norm 1 | Same |

The earlier schedule visited 304 directed samples for 50 epochs (15,200 steps). Ten exposures per unique pair permit an early learning curve while limiting repeated exposure. The existing StepLR settings (25 epochs, factor 0.5) give a constant learning rate during this shorter pilot. Every step logs BCE and its pre-clipping extractor gradient norm. E1 also logs weighted auxiliary loss and raw and weighted auxiliary gradient norms on the same forward pass. These measurements do not contribute additional terms to the optimizer objective.

Use the fixed endpoint. Report the final five-pair training diagnostic separately from the official held-out test summary. Use the existing macro-average over directional masks for positive-class IoU, balanced accuracy, precision, recall and BCE at probability threshold >0.5. Both arms use the existing official test loader and its direction weighting. The test set remains reserved for evaluating the two fixed endpoints. The earlier full-data BCE IoU of approximately 0.6822 gives historical context. E0 provides the controlled baseline. A single seed and five training pairs limit generalization claims.

## Fixed-endpoint results

Both Marvin A40 jobs completed 50 optimizer steps and evaluated the resulting checkpoint. Each allocation took 70 seconds, including startup, training and evaluation. E0 was job `29602614` and E1 was job `29602615`. The two arms produced identical first-step BCE (0.67115247) and BCE extractor gradient norm (0.09486385) before updating their weights. The configuration and subset hashes matched the committed inputs. [Final metrics, checkpoint locations and SHA-256 digests](../../research-results/semantic-overlap/anatomical-rnc/controlled-50/endpoints.json)

| Evaluation split | Arm | IoU | Balanced accuracy | Precision | Recall | BCE |
|---|---|---:|---:|---:|---:|---:|
| Five training pairs | E0 | 0 | 0.5000 | 0 | 0 | 0.682920 |
| Five training pairs | E1 | 0 | 0.5000 | 0 | 0 | 0.685595 |
| Official held-out test | E0 | 0 | 0.5000 | 0 | 0 | 0.693783 |
| Official held-out test | E1 | 0 | 0.5000 | 0 | 0 | 0.693349 |

Both endpoints classified every vertex as outside the overlap at the fixed 0.5 threshold. Every evaluated mask contained both classes. With exactly zero macro recall, every mask had zero true positives. Macro balanced accuracy of exactly 0.5 then requires specificity of one on every mask. Training contained 11,427 positive vertices among 26,020. The official loader evaluated 200 directional mask instances from 100 unique directed maps, counting 241,862 positive vertex instances among 507,864. These repeated masks share geometry.

E1 reduced held-out BCE by 0.000435 and increased training BCE by 0.002676 relative to E0. Neither difference changed a thresholded decision. E1's mean unweighted anatomical loss fell from 0.7530 over the five updates of epoch 1 to 0.5129 in epoch 10. Its weighted auxiliary extractor gradient norm exceeded the BCE norm on 26 of 50 updates. The median of the 50 per-step ratios was 1.032. Thus the auxiliary objective received a measurable optimization signal, while both models failed to recover any overlap at this budget. This single-seed run leaves the effect on overlap under longer or larger-scale training unresolved. [Per-update losses and pre-clipping extractor gradients](../../research-results/semantic-overlap/anatomical-rnc/controlled-50/steps.csv)

## Longer training diagnostic

A second fixed-budget comparison uses 1,000 updates per arm at constant LR 0.001. Both arms are measured on the same five training pairs every 50 updates, including anatomical ranks and gradient probes on E0 descriptors. [Learning curves, controls and endpoint measurements](../../research-results/semantic-overlap/anatomical-rnc/controlled-1000/README.md)

## Reproduction

Run from the root of this branch. The local frozen render metadata references the pilot's original asset paths. The committed subset also allows training and smoke verification directly on Marvin without the render assets.

```bash
PYTHONPATH=. results/semantic_overlap/encoder-env/bin/python -m unittest discover -s tests -p test_anatomical_rnc.py -v
PYTHONPATH=. results/semantic_overlap/encoder-env/bin/python tests/test_semantic_overlap_components.py
"$HOME/shape-rendering/.venv/bin/python" -m unittest discover -s tests -p test_semantic_preprocessing.py -v

out=$(mktemp -d)
"$HOME/shape-rendering/.venv/bin/python" -m scripts.semantic_overlap.prepare_anatomical_subset \
  --train results/semantic_overlap/upstream-partialsmal/PARTIALSMAL/train --out "$out/subset"
diff -r research-results/semantic-overlap/anatomical-rnc/subset "$out/subset"
```

With an authenticated Marvin SSH session, stage the lightweight experiment in a fresh scratch directory. The SSH example uses the control socket available for the recorded smoke test. Each submission makes its own code copy, process caches, private cache-directory entries and output directories. The scripts use the existing Marvin virtual environment and SLURM A40 partition.

```bash
export RSYNC_RSH="ssh -S /tmp/marvin-coarse-angel -o BatchMode=yes"
scratch=$($RSYNC_RSH marvin 'mktemp -d /lustre/scratch/data/s23ahigu_hpc-echomatch/semantic-pilot-v1/anatomical-rnc-XXXXXX')
rsync -arR --ignore-existing --exclude=__pycache__ --exclude=.DS_Store \
  train.py test.py datasets/ losses/ metrics/ models/ networks/ utils/ options/semantic_overlap/ \
  scripts/semantic_overlap/{anatomy.py,anatomical_smoke.py,anatomical_pilot.sbatch} \
  research-results/semantic-overlap/anatomical-rnc/subset/ "marvin:$scratch/code/"
$RSYNC_RSH marvin "cd '$scratch' && sbatch --parsable code/scripts/semantic_overlap/anatomical_pilot.sbatch smoke"
```

The two commands below reproduce the approved fixed-budget jobs. Each evaluates its own final checkpoint after fitting. Training metrics are in the training log, and test metrics are in the job's `code/results/semantic_overlap/*/overlap_metrics.json`.

```bash
$RSYNC_RSH marvin "cd '$scratch' && sbatch --parsable code/scripts/semantic_overlap/anatomical_pilot.sbatch anatomical_e0"
$RSYNC_RSH marvin "cd '$scratch' && sbatch --parsable code/scripts/semantic_overlap/anatomical_pilot.sbatch anatomical_e1"
```
