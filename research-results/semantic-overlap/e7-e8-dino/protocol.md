# Late DINO refinement on PartialSMAL

## Question and design

E5 improved the anatomical ordering of learned descriptors. Its mean validation IoU gain over E2 was 0.0098, with sample SD 0.0685 across the three within-seed differences. We hypothesize that a separate path from the original DINO features to the mask head could help the supervised extractor retain anatomical ordering while improving the mask prediction. The primary endpoint is update 15,200. The interaction in validation IoU, (E8 − E7) − (E5 − E2), measures the change in the marginal benefit of anatomical supervision. Positive interaction favors the hypothesis for IoU. Metric changes and individual seeds are also reported. [Historical endpoints](../e5-full-anatomical/endpoint-summary.csv)

| Arm | Refinement inputs | Training objective |
| --- | --- | --- |
| E2 | Source descriptor and attention message | BCE |
| E5 | Source descriptor and attention message | BCE + 0.1 × full anatomical RnC |
| E7 | Source descriptor, attention message and projected source DINO | BCE |
| E8 | Source descriptor, attention message and projected source DINO | BCE + 0.1 × full anatomical RnC |

The new option is `use_dino: true` on SemanticOverlapNet. Both directions use the same biased linear projection from 768 to 128. Each uses its own mesh's raw vertex-aligned DINO features. Cross-attention still queries with the original DiffusionNet descriptors and uses the other mesh's descriptors as keys and values. The residual adds the source descriptor, and the original prediction MLP produces logits. ARnC sees only the two pre-attention DiffusionNet outputs. Deployment requires DINO and mesh operators. Anatomical IDs and overlap targets are used for supervision or diagnostics.

| Trainable parameters | E2/E5 | E7/E8 |
| --- | ---: | ---: |
| DiffusionNet | 575,744 | 575,744 |
| Head, including attention | 132,097 | 246,913 |
| Total | 707,841 | 822,657 |

The extra 114,816 weights and biases (+16.2% overall) comprise 98,432 projection parameters and 16,384 new refinement weights. We initialize the original head in its historical order, copy its first-layer weights into the common input columns, and reuse its bias. PyTorch linear initialization supplies the extra columns and the projection. Every common tensor or slice must reconstruct the historical seed's SHA-256. The complete widened network has its own digest, shared by E7/E8 within each seed. The extra parameters change initial logits and backpropagation. Capacity is a confound for between-architecture comparisons. A parameter-matched control would be a separate follow-up.

## Data, training and verification

Reference checkout `0b177dd`, branch `experiment/semantic-overlap-rnc`. E7 and E8 were unused in the tracked protocols, configurations and runners at that revision. Seeds are 1234, 42 and 2027. The existing `expanded_rnc` runner fits 94 undirected training pairs across 24 fitting identities and monitors nine reserved pairs from five other identities in the official training inventory. All reported evaluation endpoints use those nine pairs. The common 50-pair monitor measures training progress. E8 also retains E5's full-fitting endpoint diagnostic. The official test inventory is outside this workflow.

The objective averages directional mask BCE equally. E8 uses E5's archived eligible vertices, symmetric anatomical RnC, temperature 0.1, inclusive tie handling and 0.1 weight on all 94 pairs. E7 loads original annotations for the common historical diagnostic. Its optimizer sees BCE alone. AdamW uses betas (0.9, 0.99), weight decay 0.01 and gradient clipping at norm 1. The learning rate is 0.001 through update 7,600 and 0.0005 thereafter. The sorted keys, epoch-indexed sampler and one-pair updates come from the original runner. The smoke replays the full sampler and checks each seed's E2/E5 receipt, including manifest digests, exact order and per-pair exposure counts. Each completed run independently checks the realized sequence. E8 checks frozen supervision digests. Both runs must match the smoke's full initial network for their seed.

## Measurements and loss retention

Validation and common fitting metrics are recorded at initialization, every 500 steps, and at 15,200. IoU, BCE, precision, recall, AUROC and average precision weight the 18 directional masks equally. Strict anatomical agreement pools correct strictly ordered comparisons. Extractor gradient diagnostics at 0, 7,500 and 15,200 give the norm of the mean BCE gradient, the norm of the mean 0.1-weighted anatomical gradient, and their cosine. In BCE arms the latter two describe a diagnostic objective. To obtain the unweighted norm, divide the weighted norm by 0.1.

Save regular checkpoints every 2,500 updates (including 15,000), the fixed endpoint, and the earliest best validation BCE and IoU checkpoints. Score descriptors at 2,500, 5,000, 7,500, 10,000, 12,500 and 15,200 following the archived grid. CPU extraction uses pre-attention features and the frozen DINO and operator caches. The unrestricted target set, stable cosine ranking, area-normalized target edge geodesics and ceil-rounded candidate budgets match the historical scorer. All 13,594 mapped queries have equal weight. Historical descriptor curves come from the archived per-seed table, joined by checkpoint hash. New checkpoints are verified before scoring. Each contrast is computed within seed and then summarized by mean and sample SD. Nine shared validation pairs and three seeds limit generalization. [Descriptor protocol](../descriptor-training-progress/protocol.md)

Each new run streams one CSV row per optimization step to disk. Rows contain step, epoch, pair, learning rate, pre-update BCE, raw anatomical loss when computed, weight, weighted loss and the float32 summed objective. An empty raw loss in E7 means unmeasured. An actual zero in E8 is retained. The final archive uses lossless gzip. Monitoring curves also contain evaluation-mode fitting and validation BCE and raw anatomical loss, so the corresponding objective is reconstructible at every check. Compare those curves on the same updates when diagnosing overfitting. A single stochastic training pair can have a very different loss from the full monitored sample.

The optional retrospective replay triggers after a configurable number of consecutive validation checks without a BCE improvement greater than `min_delta` over the running accepted best. It includes update zero, keeps the earliest tied best, and writes the trigger and best-so-far steps. The illustrative defaults are three checks and zero minimum improvement. These parameters have no effect on training, checkpoint selection or the primary fixed-budget comparisons. Stopping signals estimated on these nine pairs carry selection bias. A future prospective run can fix its rule before training.

## Reproduction

Run from the checkout containing these changes. The Marvin Python environment, Slurm account and frozen PARTIALSMAL train caches are the same as E5. Set MARVIN_SOCKET if using an existing SSH control session.

```bash
export MARVIN_SOCKET=/tmp/marvin-coarse-angel
export PYTHONPATH=.
python tests/test_semantic_overlap_components.py
python tests/test_anatomical_rnc.py
python tests/test_dino_refinement.py
stage=$(bash scripts/semantic_overlap/stage_dino.sh)
remote=(ssh -o BatchMode=yes -S "$MARVIN_SOCKET" marvin)
smoke=$("${remote[@]}" "cd '$stage' && sbatch --parsable --wait --time=00:10:00 code/scripts/semantic_overlap/expanded_rnc.sbatch smoke-E8")
"${remote[@]}" "cd '$stage' && bash code/scripts/semantic_overlap/submit_dino.sh '$smoke'"
```

The submit script records six unique arm/seed jobs and requires the completed smoke. After the jobs succeed, collect from the local checkout. The collector places checkpoints and original logs in the ignored results tree. Compact run evidence and compressed update logs go in this directory.

```bash
bash scripts/semantic_overlap/collect_dino.sh "$stage" "$smoke"
python -m scripts.semantic_overlap.descriptor_eval.dino --patience 3 --min-delta 0
```

The scoring command uses the existing E5 local CPU environment and the same validation caches and mesh/map layout as the descriptor progress study. It writes the six-checkpoint per-seed table, direction scores, full overlap and gradient curves, endpoint means, four requested paired contrasts, historical E5−E2, plots, checkpoint provenance and the retrospective stopping table.

To replay a different patience or minimum improvement using only saved validation curves, run `python -m scripts.semantic_overlap.descriptor_eval.dino --replay-only --patience 5 --min-delta 0.001`. This updates the stopping table. The `training-loss-windows.csv` table and objective plot average each run's raw training losses over the preceding 500 updates (200 for the last window) and align them with validation.

## Marvin runtime planning

For the same A40, data size, evaluation cadence and 15,200-update budget, allow about 13 minutes of allocated time for BCE alone and 18–19 minutes with full anatomical RnC. A 30-minute allocation provides headroom under comparable cache and cluster conditions. Allow queue delay separately. Five jobs waited 38 seconds and the last waited 13m52s. Its actual start was 31m32s earlier than Slurm's first estimate. The archived jobs requested one hour. [Job accounting](slurm-accounting.txt)
