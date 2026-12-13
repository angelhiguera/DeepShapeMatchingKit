# Expanded Anatomical RnC at 15,200 optimizer updates

E0 and E1 train on the same 50 annotated pairs. E2 and E3 train on all 94 pairs restricted to fitting identities. E0 and E2 use BCE alone. E1 and E3 add anatomical RnC on eligible vertices of the annotated pairs. All four runs used seed 1234.

## Fixed-budget validation

| Metric | E0 | E1 | E2 | E3 | E1 − E0 | E3 − E2 |
| --- | --- | --- | --- | --- | --- | --- |
| IoU | 0.3652 | 0.4847 | 0.5329 | 0.5638 | +0.1195 | +0.0308 |
| BCE | 1.7190 | 1.7613 | 0.8280 | 0.6636 | +0.0423 | -0.1644 |
| Balanced accuracy | 0.6085 | 0.7098 | 0.7703 | 0.7887 | +0.1013 | +0.0184 |
| Precision | 0.4782 | 0.5288 | 0.6708 | 0.7028 | +0.0505 | +0.0320 |
| Recall | 0.5317 | 0.7542 | 0.7135 | 0.7115 | +0.2225 | -0.0020 |
| AUROC | 0.6904 | 0.7595 | 0.8697 | 0.8841 | +0.0691 | +0.0144 |
| Average precision | 0.5634 | 0.6486 | 0.7132 | 0.7473 | +0.0852 | +0.0340 |
| Predicted positive fraction | 0.3633 | 0.4592 | 0.3351 | 0.3101 | +0.0959 | -0.0250 |
| Anatomical RnC | 0.9855 | 0.7211 | 1.1571 | 0.5533 | -0.2644 | -0.6037 |
| Strict agreement | 0.6829 | 0.8741 | 0.6434 | 0.9452 | +0.1912 | +0.3019 |

With 50 fitting pairs, adding the auxiliary changed validation IoU by +11.95 percentage points. IoU increased on 7 of nine pairs, decreased on 2 and tied on 0.

With 94 fitting pairs, adding the auxiliary changed validation IoU by +3.08 percentage points. IoU increased on 6 of nine pairs, decreased on 3 and tied on 0.

[Per-pair endpoint differences](paired-validation.csv) average the two directional masks within each held-out pair. Strict agreement pools the applicable strict comparisons.

![Learning curves for all four arms](learning-curves.png)

## Optimization exposures

| Arm | Pairs | BCE updates | Pairs × exposures each | Annotated exposures | Auxiliary enabled | Positive auxiliary loss |
| --- | --- | --- | --- | --- | --- | --- |
| E0 | 50 | 15200 | 50 × 304 | 15200 | 0 | 0 (0.00%) |
| E1 | 50 | 15200 | 50 × 304 | 15200 | 15200 | 14288 (94.00%) |
| E2 | 94 | 15200 | 28 × 161, 66 × 162 | 8086 | 0 | 0 (0.00%) |
| E3 | 94 | 15200 | 28 × 161, 66 × 162 | 8086 | 8086 | 7601 (50.01%) |

## Anatomical diagnostics

| Arm | Fitting RnC | Validation RnC | Fitting strict correct / total | Validation strict correct / total |
| --- | --- | --- | --- | --- |
| E0 | 0.8482 | 0.9855 | 331,183 / 461,774 (71.72%) | 76,345 / 111,802 (68.29%) |
| E1 | 0.2104 | 0.7211 | 459,363 / 461,774 (99.48%) | 97,726 / 111,802 (87.41%) |
| E2 | 0.8019 | 1.1571 | 324,428 / 461,774 (70.26%) | 71,931 / 111,802 (64.34%) |
| E3 | 0.2303 | 0.5533 | 456,231 / 461,774 (98.80%) | 105,679 / 111,802 (94.52%) |

## Feature-extractor gradient diagnostics

Gradients are from the mean BCE and the mean 0.1-weighted anatomical loss over the indicated annotated split in evaluation mode. BCE-only arms receive the same diagnostic.

| Arm | Update | Split | BCE norm | Weighted RnC norm | Cosine |
| --- | --- | --- | --- | --- | --- |
| E0 | 0 | annotated_fitting | 0.070981 | 0.0017026 | +0.0412 |
| E0 | 0 | validation | 0.12144 | 0.0017212 | +0.0350 |
| E0 | 7500 | annotated_fitting | 0.80668 | 0.37495 | +0.1583 |
| E0 | 7500 | validation | 14.805 | 1.0944 | +0.3710 |
| E0 | 15200 | annotated_fitting | 0.99692 | 0.31864 | -0.1344 |
| E0 | 15200 | validation | 28.871 | 0.91984 | +0.0253 |
| E1 | 0 | annotated_fitting | 0.070981 | 0.0017026 | +0.0412 |
| E1 | 0 | validation | 0.12144 | 0.0017212 | +0.0350 |
| E1 | 7500 | annotated_fitting | 4.352 | 0.098345 | +0.1508 |
| E1 | 7500 | validation | 8.0914 | 0.48727 | -0.2566 |
| E1 | 15200 | annotated_fitting | 0.50103 | 0.10466 | +0.1092 |
| E1 | 15200 | validation | 30.512 | 1.1991 | -0.0019 |
| E2 | 0 | annotated_fitting | 0.070981 | 0.0017026 | +0.0412 |
| E2 | 0 | validation | 0.12144 | 0.0017212 | +0.0350 |
| E2 | 7500 | annotated_fitting | 0.98638 | 0.26575 | -0.1692 |
| E2 | 7500 | validation | 5.2588 | 0.8985 | -0.5528 |
| E2 | 15200 | annotated_fitting | 0.49097 | 0.24553 | -0.4103 |
| E2 | 15200 | validation | 8.4758 | 0.52949 | -0.0877 |
| E3 | 0 | annotated_fitting | 0.070981 | 0.0017026 | +0.0412 |
| E3 | 0 | validation | 0.12144 | 0.0017212 | +0.0350 |
| E3 | 7500 | annotated_fitting | 2.276 | 0.081718 | +0.0273 |
| E3 | 7500 | validation | 5.3055 | 0.38979 | -0.2069 |
| E3 | 15200 | annotated_fitting | 0.41878 | 0.049859 | +0.2434 |
| E3 | 15200 | validation | 6.3086 | 0.56504 | +0.0414 |

## Fixed-budget checkpoints

| Arm and periodic hashes | SLURM job | Endpoint SHA-256 |
| --- | --- | --- |
| [E0](E0/checkpoint-hashes.json) | 29604235 | `a21803668f1854a385a7ed7cb63a03b8bf89498d5a8f667038b97b928133076a` |
| [E1](E1/checkpoint-hashes.json) | 29604236 | `5e5e25e18826ffc581418c0bb58eae0ae6d8eeab353cfe8fc0d31cf9b6c9c18a` |
| [E2](E2/checkpoint-hashes.json) | 29604237 | `dff6027bd9cc1f8c715f70a813c4eb96e2305511cccba012b959cb2aa3460c84` |
| [E3](E3/checkpoint-hashes.json) | 29604238 | `ba0da7975ade93ae4c14686872454ab401a8f512715e6dea26e9e2aa774e16a8` |

## Interpretation limits

The fixed validation set covers nine pairs from five held-out identities. Pair outcomes can share animal identities. There is one matched seed. The expansion annotations have structural and visibility checks, but no independent anatomical accuracy verification. Ranking agreement measures consistency with these annotations. Generalization here is measured on the reserved validation identities.

The [protocol and reproduction commands](protocol.md) document how to obtain each run. Each arm directory contains its curve, endpoint mask metrics, effective configuration, per-pair exposure counts, initialization and sample-order digests, and checkpoint hashes.
