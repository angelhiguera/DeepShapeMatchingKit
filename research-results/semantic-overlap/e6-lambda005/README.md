# Lower anatomical loss weight

E5 used λ = 0.1 and E6 used λ = 0.05. Values are means and sample standard deviations across three matched seeds at 15,200 updates. Each difference is E6 minus E5. Lower geodesic error, BCE and anatomical loss indicate improvement. Both sets of descriptors were rescored together on 13,594 mapped validation queries. The nine validation pairs cover five identities.

## Validation

| Metric | E5 | E6 | Paired difference |
| --- | --- | --- | --- |
| IoU | 0.5428 ± 0.0329 | 0.5248 ± 0.0093 | -0.0180 ± 0.0289 |
| BCE | 0.7675 ± 0.0366 | 0.7768 ± 0.0344 | 0.0093 ± 0.0585 |
| Balanced accuracy | 0.7762 ± 0.0130 | 0.7745 ± 0.0082 | -0.0018 ± 0.0173 |
| Precision | 0.6829 ± 0.0294 | 0.6990 ± 0.0186 | 0.0161 ± 0.0113 |
| Recall | 0.7123 ± 0.0280 | 0.6962 ± 0.0197 | -0.0161 ± 0.0412 |
| AUROC | 0.8861 ± 0.0044 | 0.8846 ± 0.0068 | -0.0015 ± 0.0051 |
| Average precision | 0.7449 ± 0.0148 | 0.7551 ± 0.0217 | 0.0102 ± 0.0214 |
| Predicted positive fraction | 0.3226 ± 0.0102 | 0.3080 ± 0.0041 | -0.0146 ± 0.0122 |
| Anatomical RnC | 0.5338 ± 0.0334 | 0.5406 ± 0.0551 | 0.0068 ± 0.0276 |
| Strict agreement | 0.9336 ± 0.0037 | 0.9091 ± 0.0126 | -0.0245 ± 0.0095 |
| Direct geodesic error | 0.2603 ± 0.0181 | 0.2779 ± 0.0201 | 0.0177 ± 0.0028 |
| Exact nearest neighbor | 0.0045 ± 0.0011 | 0.0036 ± 0.0004 | -0.0009 ± 0.0010 |
| Recall at 1% of target | 0.1002 ± 0.0153 | 0.0880 ± 0.0089 | -0.0123 ± 0.0146 |
| Recall at 5% of target | 0.3626 ± 0.0421 | 0.3395 ± 0.0175 | -0.0231 ± 0.0272 |
| Recall at 10% of target | 0.5469 ± 0.0437 | 0.5197 ± 0.0301 | -0.0272 ± 0.0229 |
| Recall at 25% of target | 0.8096 ± 0.0442 | 0.7755 ± 0.0223 | -0.0341 ± 0.0320 |
| Recall at 50% of target | 0.9453 ± 0.0065 | 0.9275 ± 0.0148 | -0.0178 ± 0.0084 |
| Recall at 100% of target | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.0000 ± 0.0000 |

## Common 50 fitting pairs

| Metric | E5 | E6 | Paired difference |
| --- | --- | --- | --- |
| IoU | 0.9351 ± 0.0013 | 0.9457 ± 0.0040 | 0.0107 ± 0.0030 |
| BCE | 0.0452 ± 0.0041 | 0.0392 ± 0.0014 | -0.0060 ± 0.0031 |
| Balanced accuracy | 0.9679 ± 0.0023 | 0.9756 ± 0.0024 | 0.0077 ± 0.0019 |
| Precision | 0.9778 ± 0.0077 | 0.9730 ± 0.0086 | -0.0049 ± 0.0104 |
| Recall | 0.9548 ± 0.0080 | 0.9695 ± 0.0076 | 0.0147 ± 0.0060 |
| AUROC | 0.9978 ± 0.0005 | 0.9981 ± 0.0005 | 0.0003 ± 0.0005 |
| Average precision | 0.9924 ± 0.0007 | 0.9939 ± 0.0015 | 0.0016 ± 0.0019 |
| Predicted positive fraction | 0.4027 ± 0.0050 | 0.4062 ± 0.0032 | 0.0034 ± 0.0064 |
| Anatomical RnC | 0.2260 ± 0.0026 | 0.2577 ± 0.0023 | 0.0316 ± 0.0036 |
| Strict agreement | 0.9911 ± 0.0012 | 0.9798 ± 0.0013 | -0.0113 ± 0.0018 |

## All 94 fitting pairs

| Metric | E5 | E6 | Paired difference |
| --- | --- | --- | --- |
| IoU | 0.9348 ± 0.0011 | 0.9453 ± 0.0015 | 0.0105 ± 0.0006 |
| BCE | 0.0449 ± 0.0036 | 0.0395 ± 0.0033 | -0.0055 ± 0.0004 |
| Balanced accuracy | 0.9698 ± 0.0017 | 0.9773 ± 0.0013 | 0.0076 ± 0.0010 |
| Precision | 0.9766 ± 0.0090 | 0.9720 ± 0.0079 | -0.0046 ± 0.0119 |
| Recall | 0.9563 ± 0.0094 | 0.9710 ± 0.0060 | 0.0147 ± 0.0104 |
| AUROC | 0.9982 ± 0.0004 | 0.9984 ± 0.0003 | 0.0002 ± 0.0003 |
| Average precision | 0.9943 ± 0.0007 | 0.9953 ± 0.0009 | 0.0010 ± 0.0012 |
| Predicted positive fraction | 0.3764 ± 0.0054 | 0.3800 ± 0.0032 | 0.0036 ± 0.0072 |
| Anatomical RnC | 0.2424 ± 0.0012 | 0.2766 ± 0.0009 | 0.0342 ± 0.0013 |
| Strict agreement | 0.9903 ± 0.0014 | 0.9788 ± 0.0008 | -0.0115 ± 0.0013 |

[Per-seed endpoints](paired-endpoints.csv) · [Measured exposures](exposures.csv) · [Checkpoint verification](checkpoint-verification.csv) · [Protocol](protocol.md)

Frozen-anchor similarity maps by seed. [1234](heatmaps-1234.png) · [42](heatmaps-42.png) · [2027](heatmaps-2027.png)
