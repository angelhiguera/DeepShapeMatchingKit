# Reproducibility of the overlap improvement

At 15,200 updates, adding anatomical supervision improved validation IoU for 2 of three matched seeds. The mean paired change was +1.46 percentage points with a sample standard deviation of 2.66 points.

| Seed | E2 IoU | E3 IoU | Paired change |
| --- | --- | --- | --- |
| 1234 | 0.532940 | 0.563758 | +0.030818 |
| 42 | 0.497237 | 0.526291 | +0.029054 |
| 2027 | 0.568583 | 0.552524 | -0.016059 |

## Primary endpoint

| Validation metric | E2 mean ± SD | E3 mean ± SD | Paired Δ ± SD |
| --- | --- | --- | --- |
| IoU | 0.5329 ± 0.0357 | 0.5475 ± 0.0192 | +0.0146 ± 0.0266 |
| BCE | 0.7798 ± 0.0602 | 0.6721 ± 0.0685 | -0.1077 ± 0.0550 |
| Balanced accuracy | 0.7761 ± 0.0259 | 0.7899 ± 0.0031 | +0.0138 ± 0.0229 |
| Precision | 0.6826 ± 0.0112 | 0.6806 ± 0.0196 | -0.0020 ± 0.0295 |
| Recall | 0.6969 ± 0.0674 | 0.7217 ± 0.0113 | +0.0248 ± 0.0633 |
| AUROC | 0.8716 ± 0.0020 | 0.8844 ± 0.0068 | +0.0128 ± 0.0059 |
| Average precision | 0.7345 ± 0.0195 | 0.7572 ± 0.0135 | +0.0227 ± 0.0106 |
| Predicted positive fraction | 0.3092 ± 0.0376 | 0.3131 ± 0.0050 | +0.0040 ± 0.0361 |
| Anatomical RnC | 1.0889 ± 0.0739 | 0.6093 ± 0.0485 | -0.4796 ± 0.1154 |
| Strict agreement | 0.6993 ± 0.0738 | 0.9186 ± 0.0235 | +0.2193 ± 0.0935 |

![Validation learning curves, mean and one sample SD](validation-curves.png)

## Validation-selected measurements

| Seed | Arm | Criterion | Update | IoU | BCE | Checkpoint saved |
| --- | --- | --- | --- | --- | --- | --- |
| 1234 | E2 | iou | 6000 | 0.5410 | 0.4855 | False |
| 1234 | E2 | bce | 5500 | 0.5218 | 0.4387 | False |
| 1234 | E3 | iou | 3500 | 0.6028 | 0.4380 | False |
| 1234 | E3 | bce | 2500 | 0.5179 | 0.3237 | True |
| 42 | E2 | iou | 15000 | 0.5662 | 0.7759 | True |
| 42 | E2 | bce | 3000 | 0.5551 | 0.3533 | True |
| 42 | E3 | iou | 5000 | 0.5602 | 0.3651 | True |
| 42 | E3 | bce | 2500 | 0.5451 | 0.3228 | True |
| 2027 | E2 | iou | 7500 | 0.6110 | 0.5556 | True |
| 2027 | E2 | bce | 4500 | 0.5914 | 0.3228 | True |
| 2027 | E3 | iou | 4000 | 0.6060 | 0.3721 | True |
| 2027 | E3 | bce | 2500 | 0.5677 | 0.3402 | True |

The nine validation pairs supply both the selection criterion and the selected-checkpoint metrics. These values have selection optimism. The historical seed retained periodic checkpoints. Its other retrospective extrema are measurements only.

## Controls and interpretation

Each arm saw the same 94 pairs restricted to the 24 fitting identities and the same 15,200 BCE updates. E3 received positive auxiliary loss on 7,601 updates. The original epoch-seeded sampler gives the same order across seeds. The seeds vary initialization and training randomness. Network and order digests match within each seed. Three runs on the same nine validation pairs from five identities measure seed variation, not variation across independently sampled validation populations. The anatomical annotations have no independent accuracy verification.

Per-seed curves contain all fitting and validation metrics and the gradient diagnostics. The [paired endpoints](paired-endpoints.csv), [across-seed curves](curves-across-seeds.csv) and [selected checkpoint hashes](validation-selected.csv) accompany the [reproduction commands](protocol.md).
