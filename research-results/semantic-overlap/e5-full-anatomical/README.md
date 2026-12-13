# E5 full anatomical supervision

Expanding anatomical supervision from 50 to 94 fitting pairs improved mean validation anatomical ranking and descriptor retrieval. E3 retained the highest mean validation overlap IoU. E5 led all four arms on mean strict anatomical agreement, direct geodesic error and Recall@K at each budget from 1% through 50%.

Seed 42 accounted for the mean reduction in geodesic error and the mean gains at the 1%, 5% and 10% recall budgets. On each of those measures, seeds 1234 and 2027 favored E3. At the 50% budget all three seeds favored E5. The paired results therefore support a consistent gain at the broadest nontrivial retrieval budget and a seed-dependent result at tighter budgets.

## Validation IoU at 15,200 updates

| Seed | E2 | E3 | E4 | E5 | E5 − E3 |
| --- | --- | --- | --- | --- | --- |
| 1234 | 0.53294 | 0.56376 | 0.52559 | 0.54085 | -0.02291 |
| 42 | 0.49724 | 0.52629 | 0.54388 | 0.57654 | +0.05025 |
| 2027 | 0.56858 | 0.55252 | 0.53683 | 0.51089 | -0.04164 |

The metric tables give means and sample standard deviations across the three matched seeds. Paired differences are E5 minus the baseline. Smaller BCE, anatomical loss and geodesic error indicate improvement. Predicted positive fraction describes output prevalence.

## Reserved validation

| Metric | E2 | E3 | E4 | E5 | Paired E5 − E3 |
| --- | --- | --- | --- | --- | --- |
| IoU | 0.5329 ± 0.0357 | 0.5475 ± 0.0192 | 0.5354 ± 0.0092 | 0.5428 ± 0.0329 | -0.0048 ± 0.0486 |
| BCE | 0.7798 ± 0.0602 | 0.6721 ± 0.0685 | 0.8775 ± 0.1081 | 0.7675 ± 0.0366 | 0.0954 ± 0.0955 |
| Balanced accuracy | 0.7761 ± 0.0259 | 0.7899 ± 0.0031 | 0.7780 ± 0.0122 | 0.7762 ± 0.0130 | -0.0137 ± 0.0160 |
| Precision | 0.6826 ± 0.0112 | 0.6806 ± 0.0196 | 0.7091 ± 0.0130 | 0.6829 ± 0.0294 | 0.0023 ± 0.0356 |
| Recall | 0.6969 ± 0.0674 | 0.7217 ± 0.0113 | 0.6838 ± 0.0206 | 0.7123 ± 0.0280 | -0.0094 ± 0.0373 |
| AUROC | 0.8716 ± 0.0020 | 0.8844 ± 0.0068 | 0.8649 ± 0.0166 | 0.8861 ± 0.0044 | 0.0017 ± 0.0111 |
| Average precision | 0.7345 ± 0.0195 | 0.7572 ± 0.0135 | 0.7524 ± 0.0290 | 0.7449 ± 0.0148 | -0.0123 ± 0.0278 |
| Predicted positive fraction | 0.3092 ± 0.0376 | 0.3131 ± 0.0050 | 0.2920 ± 0.0147 | 0.3226 ± 0.0102 | 0.0095 ± 0.0151 |
| Anatomical RnC | 1.0889 ± 0.0739 | 0.6093 ± 0.0485 | 1.2354 ± 0.0404 | 0.5338 ± 0.0334 | -0.0755 ± 0.0795 |
| Strict agreement | 0.6993 ± 0.0738 | 0.9186 ± 0.0235 | 0.4598 ± 0.0333 | 0.9336 ± 0.0037 | 0.0150 ± 0.0272 |

![Validation learning curves](curves-validation.png)

## Unrestricted direct correspondence

| Metric | E2 | E3 | E4 | E5 | Paired E5 − E3 |
| --- | --- | --- | --- | --- | --- |
| Direct geodesic error | 0.3122 ± 0.0046 | 0.2694 ± 0.0283 | 0.3148 ± 0.0203 | 0.2603 ± 0.0181 | -0.0091 ± 0.0432 |
| Exact nearest neighbor | 0.0036 ± 0.0003 | 0.0042 ± 0.0004 | 0.0047 ± 0.0007 | 0.0045 ± 0.0011 | 0.0002 ± 0.0012 |
| Recall at 1% of target | 0.0750 ± 0.0069 | 0.0990 ± 0.0149 | 0.0991 ± 0.0081 | 0.1002 ± 0.0153 | 0.0013 ± 0.0220 |
| Recall at 5% of target | 0.2825 ± 0.0261 | 0.3421 ± 0.0289 | 0.3240 ± 0.0136 | 0.3626 ± 0.0421 | 0.0205 ± 0.0605 |
| Recall at 10% of target | 0.4547 ± 0.0373 | 0.5187 ± 0.0288 | 0.4807 ± 0.0103 | 0.5469 ± 0.0437 | 0.0282 ± 0.0666 |
| Recall at 25% of target | 0.7149 ± 0.0245 | 0.7885 ± 0.0303 | 0.7072 ± 0.0094 | 0.8096 ± 0.0442 | 0.0211 ± 0.0738 |
| Recall at 50% of target | 0.8901 ± 0.0141 | 0.9236 ± 0.0179 | 0.8858 ± 0.0073 | 0.9453 ± 0.0065 | 0.0217 ± 0.0244 |
| Recall at 100% of target | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.0000 ± 0.0000 |

![Recall at fixed target budgets](recall.png)

The four frozen queries and ground-truth vertices use the same camera and cosine scale in each panel. [Seed 1234](heatmaps-1234.png) · [Seed 42](heatmaps-42.png) · [Seed 2027](heatmaps-2027.png)

## Common 50 fitting pairs

| Metric | E2 | E3 | E4 | E5 | Paired E5 − E3 |
| --- | --- | --- | --- | --- | --- |
| IoU | 0.9405 ± 0.0048 | 0.9446 ± 0.0047 | 0.9470 ± 0.0022 | 0.9351 ± 0.0013 | -0.0095 ± 0.0036 |
| BCE | 0.0419 ± 0.0025 | 0.0387 ± 0.0061 | 0.0370 ± 0.0030 | 0.0452 ± 0.0041 | 0.0065 ± 0.0101 |
| Balanced accuracy | 0.9738 ± 0.0042 | 0.9754 ± 0.0014 | 0.9767 ± 0.0023 | 0.9679 ± 0.0023 | -0.0075 ± 0.0021 |
| Precision | 0.9735 ± 0.0074 | 0.9749 ± 0.0060 | 0.9751 ± 0.0034 | 0.9778 ± 0.0077 | 0.0029 ± 0.0124 |
| Recall | 0.9642 ± 0.0096 | 0.9660 ± 0.0022 | 0.9692 ± 0.0044 | 0.9548 ± 0.0080 | -0.0112 ± 0.0095 |
| AUROC | 0.9980 ± 0.0004 | 0.9979 ± 0.0003 | 0.9983 ± 0.0001 | 0.9978 ± 0.0005 | -0.0001 ± 0.0004 |
| Average precision | 0.9931 ± 0.0020 | 0.9927 ± 0.0010 | 0.9945 ± 0.0012 | 0.9924 ± 0.0007 | -0.0004 ± 0.0005 |
| Predicted positive fraction | 0.4040 ± 0.0049 | 0.4039 ± 0.0017 | 0.4048 ± 0.0015 | 0.4027 ± 0.0050 | -0.0012 ± 0.0054 |
| Anatomical RnC | 0.7648 ± 0.0330 | 0.2403 ± 0.0125 | 0.9786 ± 0.0428 | 0.2260 ± 0.0026 | -0.0143 ± 0.0151 |
| Strict agreement | 0.7488 ± 0.0403 | 0.9850 ± 0.0043 | 0.5180 ± 0.0064 | 0.9911 ± 0.0012 | 0.0061 ± 0.0049 |

![Common fitting learning curves](curves-annotated_fitting.png)

## All 94 fitting pairs

| Metric | E2 | E3 | E4 | E5 | Paired E5 − E3 |
| --- | --- | --- | --- | --- | --- |
| IoU | 0.9391 ± 0.0041 | 0.9449 ± 0.0067 | 0.9467 ± 0.0067 | 0.9348 ± 0.0011 | -0.0101 ± 0.0068 |
| BCE | 0.0415 ± 0.0023 | 0.0374 ± 0.0061 | 0.0368 ± 0.0054 | 0.0449 ± 0.0036 | 0.0075 ± 0.0095 |
| Balanced accuracy | 0.9737 ± 0.0036 | 0.9765 ± 0.0020 | 0.9773 ± 0.0036 | 0.9698 ± 0.0017 | -0.0067 ± 0.0013 |
| Precision | 0.9749 ± 0.0075 | 0.9763 ± 0.0074 | 0.9751 ± 0.0026 | 0.9766 ± 0.0090 | 0.0003 ± 0.0146 |
| Recall | 0.9619 ± 0.0091 | 0.9660 ± 0.0018 | 0.9693 ± 0.0055 | 0.9563 ± 0.0094 | -0.0097 ± 0.0112 |
| AUROC | 0.9983 ± 0.0002 | 0.9984 ± 0.0003 | 0.9984 ± 0.0003 | 0.9982 ± 0.0004 | -0.0001 ± 0.0005 |
| Average precision | 0.9947 ± 0.0013 | 0.9948 ± 0.0007 | 0.9953 ± 0.0001 | 0.9943 ± 0.0007 | -0.0005 ± 0.0009 |
| Predicted positive fraction | 0.3769 ± 0.0045 | 0.3770 ± 0.0023 | 0.3785 ± 0.0008 | 0.3764 ± 0.0054 | -0.0006 ± 0.0066 |
| Anatomical RnC | 0.8431 ± 0.0252 | 0.3646 ± 0.0116 | 1.0934 ± 0.0355 | 0.2424 ± 0.0012 | -0.1221 ± 0.0126 |
| Strict agreement | 0.7367 ± 0.0355 | 0.9294 ± 0.0113 | 0.4936 ± 0.0107 | 0.9903 ± 0.0014 | 0.0609 ± 0.0120 |

Each arm's three fixed checkpoints were evaluated against the same full anatomical targets. E5 gained 0.0061 in mean strict agreement over E3 on the original 50 fitting pairs and 0.0609 on all 94. The latter includes the 44 pairs that first supplied anatomical supervision in E5. Both are in-sample diagnostics.

## Measured E5 exposures

| Seed | BCE | Aux enabled | Positive loss | Zero loss | Ordinal pair | Tie-only pair | Tie-only anchor exposures |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1234 | 15200 | 15200 | 14554 | 646 | 14554 | 0 | 721062 |
| 42 | 15200 | 15200 | 14554 | 646 | 14554 | 0 | 721062 |
| 2027 | 15200 | 15200 | 14554 | 646 | 14554 | 0 | 721062 |

The epoch-indexed sampler used the same pair order in all runs. The four fitting pairs with an empty endpoint account for the 646 zero-loss updates in each seed. The 721,062 tie-only anchor exposures occurred within sampled pairs that also contained informative anchors.

All three jobs completed with exit code zero. Initial parameter hashes matched each seed's E2, E3 and E4 runs. Sample-order digests, per-pair exposure counts and manifest hashes matched as well. All 27 periodic, endpoint and validation-selected E5 checkpoint files passed SHA-256, optimizer-step and scheduler-step checks. [Marvin accounting](slurm-accounting.txt) · [Checkpoint verification](checkpoint-verification.csv)

The validation population comprises nine fixed pairs across five identities. Seed variation does not quantify variation across validation populations. The annotations have no independent anatomical accuracy assessment. Validation-selected extrema reuse the selection sample.

[Protocol and limitations](protocol.md) · [Paired changes against every baseline](paired-endpoints.csv) · [Endpoint means and SDs](endpoint-summary.csv) · [Validation selections](validation-selected.csv) · [Training controls](matched-controls.csv) · [Coverage and gallery](../anatomical-expansion-v2/README.md)
