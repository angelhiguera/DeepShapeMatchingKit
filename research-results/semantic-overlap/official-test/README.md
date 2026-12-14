# Generalization of overlap prediction to unseen PartialSMAL species

E3 (coarse anatomy on 50 fitting pairs) and E5 (expanded anatomy on 94) reached nearly identical mean IoU on the official split, 0.6788 and 0.6786. Their paired gains over E2 were 0.0255 and 0.0252. Each beat E2 in two of three seeds, with the largest gains at seed 1234. E4's mean IoU was within 0.0004 of E2. E6 gained 0.0171 and had the highest mean recall among E2–E6. E3 had the lowest mean BCE and the highest mean precision, AUROC and average precision among our arms.

The published EchoMatch predictor reached 0.8475 IoU. It uses a different overlap head, correspondence-supervised training objectives and the full official training inventory. Its margin includes these differences. [Architecture, training and reference procedure](protocol.md)

## Official test results

Each checkpoint saw 50 undirected pairs once and produced 100 directional masks across 89 partial meshes from 20 cougar, hippo and horse identities. There are 253,932 vertex decisions per predictor. All metrics give each directional mask equal weight. Entries for E2–E6 show the three-seed mean ± sample SD. EchoMatch supplies one published checkpoint. The positive fraction is descriptive and has no preferred direction.

| Metric | E2 | E3 | E4 | E5 | E6 | EchoMatch |
|---|---:|---:|---:|---:|---:|---:|
| IoU | 0.6533 ± 0.0422 | 0.6788 ± 0.0278 | 0.6537 ± 0.0269 | 0.6786 ± 0.0225 | 0.6705 ± 0.0135 | 0.8475 |
| BCE ↓ | 0.7361 ± 0.2144 | 0.4577 ± 0.0804 | 0.5955 ± 0.2652 | 0.5173 ± 0.1563 | 0.6425 ± 0.1749 | 0.3454 |
| Balanced accuracy | 0.7775 ± 0.0312 | 0.8062 ± 0.0128 | 0.7827 ± 0.0231 | 0.8023 ± 0.0128 | 0.7954 ± 0.0115 | 0.9275 |
| Precision | 0.7667 ± 0.0318 | 0.8062 ± 0.0114 | 0.7716 ± 0.0328 | 0.8006 ± 0.0090 | 0.7760 ± 0.0145 | 0.9253 |
| Recall | 0.7815 ± 0.0439 | 0.7879 ± 0.0401 | 0.7880 ± 0.0279 | 0.8027 ± 0.0323 | 0.8062 ± 0.0041 | 0.9101 |
| AUROC | 0.8517 ± 0.0230 | 0.8758 ± 0.0133 | 0.8579 ± 0.0227 | 0.8730 ± 0.0016 | 0.8535 ± 0.0137 | 0.9784 |
| Average precision | 0.8269 ± 0.0278 | 0.8573 ± 0.0143 | 0.8381 ± 0.0214 | 0.8478 ± 0.0028 | 0.8399 ± 0.0138 | 0.9772 |
| Predicted positive fraction | 0.4942 ± 0.0098 | 0.4682 ± 0.0249 | 0.4880 ± 0.0051 | 0.4840 ± 0.0190 | 0.4915 ± 0.0090 | 0.4621 |

## Paired differences from E2

Each entry is the mean ± sample SD of three within-seed differences. Negative BCE indicates lower loss. The reference column subtracts each E2 seed from the same EchoMatch score, so its dispersion comes entirely from E2. The variation in the E3 and E5 paired IoU gains exceeds their mean gains.

| Metric | E3 | E4 | E5 | E6 | EchoMatch |
|---|---:|---:|---:|---:|---:|
| IoU | +0.0255 ± 0.0577 | +0.0003 ± 0.0621 | +0.0252 ± 0.0642 | +0.0171 ± 0.0522 | +0.1942 ± 0.0422 |
| BCE ↓ | -0.2784 ± 0.1414 | -0.1406 ± 0.4224 | -0.2188 ± 0.3152 | -0.0936 ± 0.3759 | -0.3907 ± 0.2144 |
| Balanced accuracy | +0.0287 ± 0.0374 | +0.0052 ± 0.0480 | +0.0248 ± 0.0436 | +0.0178 ± 0.0415 | +0.1500 ± 0.0312 |
| Precision | +0.0395 ± 0.0364 | +0.0049 ± 0.0550 | +0.0338 ± 0.0407 | +0.0093 ± 0.0456 | +0.1586 ± 0.0318 |
| Recall | +0.0064 ± 0.0598 | +0.0066 ± 0.0640 | +0.0212 ± 0.0760 | +0.0247 ± 0.0406 | +0.1286 ± 0.0439 |
| AUROC | +0.0240 ± 0.0338 | +0.0061 ± 0.0369 | +0.0213 ± 0.0246 | +0.0018 ± 0.0342 | +0.1267 ± 0.0230 |
| Average precision | +0.0304 ± 0.0390 | +0.0111 ± 0.0359 | +0.0209 ± 0.0305 | +0.0130 ± 0.0411 | +0.1503 ± 0.0278 |
| Predicted positive fraction | -0.0260 ± 0.0219 | -0.0062 ± 0.0148 | -0.0102 ± 0.0265 | -0.0027 ± 0.0024 | -0.0321 ± 0.0098 |

## Individual test IoUs and selected updates

Parentheses give the update selected solely on validation IoU. Fourteen of 15 runs selected an intermediate checkpoint. The frozen manifest and protocol were committed and pushed at `d9c7122` before official inference. Only the 15 selected experimental checkpoints and one external reference were evaluated on test. [Selection, validation metrics and hashes](selection.json) · [All metrics by seed](per-seed.csv) · [Individual paired differences](paired-vs-e2.csv)

| Seed | E2 | E3 | E4 | E5 | E6 |
|---|---:|---:|---:|---:|---:|
| 1234 | 0.6049 (15,200) | 0.6927 (10,000) | 0.6748 (7,500) | 0.7028 (2,500) | 0.6795 (5,000) |
| 42 | 0.6823 (10,000) | 0.6969 (5,000) | 0.6628 (2,500) | 0.6583 (12,500) | 0.6550 (12,500) |
| 2027 | 0.6728 (7,500) | 0.6467 (2,500) | 0.6234 (12,500) | 0.6746 (5,000) | 0.6769 (10,000) |

## Species and overlap fraction

The hippo–horse combination accounts for 33 of the 50 pairs. E5 had the highest IoU of our arms on cougar–hippo, the smallest group with five pairs. For masks with less than 25% ground-truth overlap, all four auxiliary arms improved on E2, by 0.0450 to 0.0819 IoU. For masks with 50% to under 75% overlap, all four scored below E2. These are averages on the observed inventory. [Subgroup results for every seed and metric](subgroups-per-seed.csv) · [Subgroup means and sample SDs](subgroups-summary.csv)

| Species pair | Masks | E2 | E3 | E4 | E5 | E6 | EchoMatch |
|---|---:|---:|---:|---:|---:|---:|---:|
| cougar × hippo | 10 | 0.5217 | 0.5416 | 0.5299 | 0.5872 | 0.5414 | 0.8460 |
| cougar × horse | 24 | 0.8372 | 0.8707 | 0.8688 | 0.8659 | 0.8336 | 0.9443 |
| hippo × horse | 66 | 0.6064 | 0.6298 | 0.5942 | 0.6243 | 0.6307 | 0.8126 |

| GT overlap fraction | Masks | E2 | E3 | E4 | E5 | E6 | EchoMatch |
|---|---:|---:|---:|---:|---:|---:|---:|
| [0,0.25) | 18 | 0.4972 | 0.5714 | 0.5422 | 0.5791 | 0.5780 | 0.8048 |
| [0.25,0.50) | 37 | 0.6108 | 0.6409 | 0.6231 | 0.6437 | 0.6565 | 0.8429 |
| [0.50,0.75) | 31 | 0.7118 | 0.7095 | 0.6817 | 0.7061 | 0.6704 | 0.8521 |
| [0.75,1] | 14 | 0.8369 | 0.8489 | 0.8154 | 0.8377 | 0.8264 | 0.9045 |

## Predicted masks

At seed 1234, E6 recovered the overlapping region on a hippo cut where E2 predicted overlap largely on the opposite end (IoU 0.933 versus 0.083). On the horse cut in the last row, E6 missed most of the ground-truth overlap and fell to 0.031, while E2 reached 0.628. The middle row shows the prespecified median E6-minus-E2 change. Each row uses the same mesh view across methods. [Example identities and differences](visual-cases.csv)

![Ground-truth and predicted source-mesh overlap for the largest gain, median change and largest decline](mask-comparison.png)

## Evidence and reproduction

The exploratory five-pair training pilot had already used this official test split. Its 100 unique directional ground-truth masks match the current masks exactly. The split therefore has prior research exposure. Selection for this experiment used only the nine training-split validation pairs. [Historical pilot](../anatomical-rnc/heldout-1000/README.md) · [Frozen protocol](protocol.md)

The local CPU run used the existing PyTorch environment and the official cached DINO features and mesh operators. The test data and all used caches matched the source SHA-256 digests on Marvin. Each model loaded its selected state strictly after checking its file hash and update. The baseline required no installation. On a training-split validation pair, its two probability vectors matched the authors' overlap inference code exactly. [Runtime, input and prediction hashes](evaluation.json) · [EchoMatch parity check](echomatch-parity.json)

The standalone compressed archive contains the 16 continuous predictions and ground truth for every vertex decision. Array `direction[i]` names the source and partner separated by `__`. Slice each prediction and the Boolean `gt` array from `offsets[i]` through `offsets[i+1]` (exclusive). E2–E6 arrays hold logits and `EchoMatch_published` holds probabilities. Independently rescoring the archive reproduced every directional metric, with maximum BCE difference below 0.000001 from float precision. [Vertex scores](vertex-scores.npz) · [Verification](verification.json) · [All 1,600 directional rows](per-direction.csv) · [All 800 pair rows](per-pair.csv)

From the repository root, stage each selected checkpoint under `results/semantic_overlap/` at the same experiment and seed path as its source record, and expose the official test tree with its maps, shapes, diffusion and DINO caches. The inference command creates a new raw output directory. Set `TEST_ROOT` to the official test directory and `RAW_OUT` to a new directory. Use the reporting environment with pandas and Matplotlib for the final command.

```bash
python -m scripts.semantic_overlap.official_test.freeze | diff - research-results/semantic-overlap/official-test/selection.json
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -m scripts.semantic_overlap.official_test.evaluate "$TEST_ROOT" "$RAW_OUT"
python -m scripts.semantic_overlap.official_test.report "$RAW_OUT"
```
