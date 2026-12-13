# Fine-grained Semantic RnC

E3 had the highest mean overlap IoU and the lowest mean direct geodesic error across the three seeds. E4 beat E3 on both measures for seed 42. E3 retained the true vertex more often within the top 10% of targets at all three seeds. At the smallest 1% budget the mean recalls were nearly identical.

## Primary endpoint

Seed-matched comparisons at 15,200 optimizer updates. All dispersions are sample standard deviations across seeds.

| Seed | E2 IoU | E3 IoU | E4 IoU | E4 − E3 |
| --- | --- | --- | --- | --- |
| 1234 | 0.5329 | 0.5638 | 0.5256 | -0.0382 |
| 42 | 0.4972 | 0.5263 | 0.5439 | +0.0176 |
| 2027 | 0.5686 | 0.5525 | 0.5368 | -0.0157 |

| Metric | E2 mean ± SD | E3 mean ± SD | E4 mean ± SD | Paired E4 − E3 |
| --- | --- | --- | --- | --- |
| IoU | 0.5329 ± 0.0357 | 0.5475 ± 0.0192 | 0.5354 ± 0.0092 | -0.0121 ± 0.0281 |
| BCE | 0.7798 ± 0.0602 | 0.6721 ± 0.0685 | 0.8775 ± 0.1081 | 0.2054 ± 0.1618 |
| Balanced accuracy | 0.7761 ± 0.0259 | 0.7899 ± 0.0031 | 0.7780 ± 0.0122 | -0.0119 ± 0.0117 |
| Precision | 0.6826 ± 0.0112 | 0.6806 ± 0.0196 | 0.7091 ± 0.0130 | 0.0285 ± 0.0320 |
| Recall | 0.6969 ± 0.0674 | 0.7217 ± 0.0113 | 0.6838 ± 0.0206 | -0.0379 ± 0.0210 |
| AUROC | 0.8716 ± 0.0020 | 0.8844 ± 0.0068 | 0.8649 ± 0.0166 | -0.0195 ± 0.0227 |
| Average precision | 0.7345 ± 0.0195 | 0.7572 ± 0.0135 | 0.7524 ± 0.0290 | -0.0047 ± 0.0328 |
| Predicted positive fraction | 0.3092 ± 0.0376 | 0.3131 ± 0.0050 | 0.2920 ± 0.0147 | -0.0212 ± 0.0194 |
| Anatomical RnC | 1.0889 ± 0.0739 | 0.6093 ± 0.0485 | 1.2354 ± 0.0404 | 0.6262 ± 0.0867 |
| Strict agreement | 0.6993 ± 0.0738 | 0.9186 ± 0.0235 | 0.4598 ± 0.0333 | -0.4588 ± 0.0321 |

![Validation learning curves](overlap-curves.png)

The anatomical loss and strict agreement above use the original seven-node graph as common diagnostics for all three arms. E4 optimizes the separate FG-CLIP fine-name loss. Its scale depends on the number, sizes and ranks of the fine-name groups and does not support a direct numerical comparison with graph loss.

## Direct correspondence

| Metric | E2 mean ± SD | E3 mean ± SD | E4 mean ± SD | Paired E4 − E3 |
| --- | --- | --- | --- | --- |
| Direct geodesic error | 0.3122 ± 0.0046 | 0.2694 ± 0.0283 | 0.3148 ± 0.0203 | 0.0453 ± 0.0481 |
| Exact NN | 0.0036 ± 0.0003 | 0.0042 ± 0.0004 | 0.0047 ± 0.0007 | 0.0004 ± 0.0009 |
| Recall at 1% of target | 0.0750 ± 0.0069 | 0.0990 ± 0.0149 | 0.0991 ± 0.0081 | 0.0002 ± 0.0207 |
| Recall at 5% of target | 0.2825 ± 0.0261 | 0.3421 ± 0.0289 | 0.3240 ± 0.0136 | -0.0180 ± 0.0420 |
| Recall at 10% of target | 0.4547 ± 0.0373 | 0.5187 ± 0.0288 | 0.4807 ± 0.0103 | -0.0381 ± 0.0382 |
| Recall at 25% of target | 0.7149 ± 0.0245 | 0.7885 ± 0.0303 | 0.7072 ± 0.0094 | -0.0813 ± 0.0264 |
| Recall at 50% of target | 0.8901 ± 0.0141 | 0.9236 ± 0.0179 | 0.8858 ± 0.0073 | -0.0378 ± 0.0109 |
| Recall at 100% of target | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.0000 ± 0.0000 |

![Recall curves](recall.png)

The 13,594 mapped queries from both directions of nine validation pairs use unrestricted target sets. Each seed has its own full score on the same queries. Heatmaps use the four previously published source and ground-truth vertex IDs unchanged. Stars mark queries and rings mark true targets.

[Seed 1234 heatmaps](heatmaps-1234.png) · [Seed 42 heatmaps](heatmaps-42.png) · [Seed 2027 heatmaps](heatmaps-2027.png)

## Validation-selected checkpoints

| Seed | Arm | Criterion | Update | IoU | BCE |
| --- | --- | --- | --- | --- | --- |
| 1234 | E2 | iou | 6000 | 0.5410 | 0.4855 |
| 1234 | E2 | bce | 5500 | 0.5218 | 0.4387 |
| 1234 | E3 | iou | 3500 | 0.6028 | 0.4380 |
| 1234 | E3 | bce | 2500 | 0.5179 | 0.3237 |
| 1234 | E4 | iou | 2000 | 0.5753 | 0.4000 |
| 1234 | E4 | bce | 5500 | 0.5751 | 0.3726 |
| 42 | E2 | iou | 15000 | 0.5662 | 0.7759 |
| 42 | E2 | bce | 3000 | 0.5551 | 0.3533 |
| 42 | E3 | iou | 5000 | 0.5602 | 0.3651 |
| 42 | E3 | bce | 2500 | 0.5451 | 0.3228 |
| 42 | E4 | iou | 2000 | 0.5867 | 0.3775 |
| 42 | E4 | bce | 3000 | 0.5810 | 0.3339 |
| 2027 | E2 | iou | 7500 | 0.6110 | 0.5556 |
| 2027 | E2 | bce | 4500 | 0.5914 | 0.3228 |
| 2027 | E3 | iou | 4000 | 0.6060 | 0.3721 |
| 2027 | E3 | bce | 2500 | 0.5677 | 0.3402 |
| 2027 | E4 | iou | 3000 | 0.6024 | 0.3424 |
| 2027 | E4 | bce | 3000 | 0.6024 | 0.3424 |

Checkpoint selection and its measurement share the same validation pairs. Historical seed-1234 extrema are recorded even when the corresponding weights were never saved. [Selection receipts](validation-selected.csv)

## Eligibility and limitations

Vertex eligibility matched E3 exactly on all 95 meshes. The fitting set has 379 eligible original regions pooled into 363 within-mesh groups. Validation has 95 regions pooled into 92 groups. Two fitting meshes have no eligible vertices. Each seed received 15,200 BCE updates, 8,086 annotated pair exposures and 7,601 positive E4 auxiliary losses (50.01% of updates). Across splits the frozen vocabulary contains 138 distinct canonical names. [Per-seed effective auxiliary exposures](exposures.csv)

These results measure seed variation on the same nine pairs and five validation identities. The fine names were derived from the existing descriptions, with no independent verification of their anatomical accuracy. This experiment uses the original frozen refinement throughout.

[Protocol and reproduction commands](protocol.md) · [Endpoint statistics](endpoint-summary.csv) · [Paired per-seed results](paired-endpoints.csv)
