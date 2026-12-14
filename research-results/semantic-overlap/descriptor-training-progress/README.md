# Descriptor quality over training

**Direct correspondence generally peaked early.** Every arm reached its lowest mean normalized geodesic error and highest mean recall at the 10% target budget by update 5,000 on the six-checkpoint grid. From the first scored checkpoint at or after each run's minimum validation BCE to update 15,200, fitting BCE fell and validation BCE rose in all 12 runs. Over that span, geodesic error worsened in 10 runs and 10%-budget recall fell in 11.

**E5 showed a late recovery.** From update 7,500 to 15,200 its mean geodesic error fell from 0.2868 to 0.2603 and its 10%-budget recall rose from 0.5102 to 0.5469, while validation BCE rose from 0.6057 to 0.7675. Its best observed values for both descriptor metrics were still at 2,500. E4 showed the clearest sustained degradation. Its mean geodesic error increased at every sampled update after 2,500. E4 led all four arms on mean geodesic error and 10%-budget recall at 2,500. E5 led on both at 15,200.

## Early and final descriptors

The early checkpoint shown is the one with the lowest observed arm-mean geodesic error. It also had the highest observed arm-mean 10%-budget recall in each case. Values give mean ± sample SD across the three seeds. Recall uses a percentage of the target vertex count.

| Arm | Early update | Early geodesic ↓ | Final geodesic ↓ | Early recall at 10% ↑ | Final recall at 10% ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| E2 | 5,000 | 0.2816 ± 0.0354 | 0.3122 ± 0.0046 | 0.4842 ± 0.0541 | 0.4547 ± 0.0373 |
| E3 | 2,500 | 0.2518 ± 0.0137 | 0.2694 ± 0.0283 | 0.5674 ± 0.0158 | 0.5187 ± 0.0288 |
| E4 | 2,500 | 0.2278 ± 0.0053 | 0.3148 ± 0.0203 | 0.6067 ± 0.0261 | 0.4807 ± 0.0103 |
| E5 | 2,500 | 0.2482 ± 0.0064 | 0.2603 ± 0.0181 | 0.5873 ± 0.0354 | 0.5469 ± 0.0437 |

![Validation overlap, anatomical agreement and direct descriptor metrics by seed and checkpoint](overlap-and-descriptors.png)

## What continued to improve after the BCE minimum?

For each seed the starting point is the first requested checkpoint at or after the minimum of the *full* logged validation BCE curve. These starting updates range from 2,500 to 7,500. Each entry below gives the mean and sample SD of the three within-seed changes to 15,200. Higher strict agreement means that more eligible anatomical category pairs are ranked in the prescribed graph order.

| Arm | Δ validation BCE | Δ IoU | Δ strict agreement | Δ geodesic error | Δ recall at 10% |
| --- | ---: | ---: | ---: | ---: | ---: |
| E2 | +0.2952 ± 0.1380 | +0.0119 ± 0.0340 | −0.0465 ± 0.0174 | +0.0430 ± 0.0208 | −0.0465 ± 0.0388 |
| E3 | +0.3433 ± 0.0769 | +0.0040 ± 0.0364 | +0.0405 ± 0.0352 | +0.0176 ± 0.0161 | −0.0486 ± 0.0173 |
| E4 | +0.4090 ± 0.0942 | +0.0055 ± 0.0366 | +0.0203 ± 0.0249 | +0.0357 ± 0.0358 | −0.0493 ± 0.0403 |
| E5 | +0.3587 ± 0.0861 | +0.0267 ± 0.0461 | +0.0260 ± 0.0133 | +0.0001 ± 0.0260 | −0.0028 ± 0.0465 |

- Strict anatomical agreement improved for every E3 and E5 seed over this span. All three E3 seeds nevertheless had higher geodesic error and lower recall at 10%. E5 seed 42 improved on both descriptor measures, offsetting losses for seeds 1234 and 2027 in the mean.
- IoU rose in six runs and fell in six despite higher validation BCE in all 12. Using maximum logged IoU as the timing reference also gave limited evidence of continued improvement. Among 11 runs with a later scored checkpoint, geodesic error improved in three and 10%-budget recall improved in three.
- Short windows sometimes favored later checkpoints. Of 60 adjacent within-run intervals, 44 combined falling fitting BCE with rising validation BCE. Geodesic error improved in 18 of those 44 intervals, recall at 10% improved in 16, and strict agreement improved in 28.

![Recall trajectories by training progress for all six budgets and all three seeds](recall-by-budget.png)

The three seeds reuse the same nine validation pairs. The six descriptor measurements per run establish the observed changes and can miss intervening extrema. Early peaks are retrospective extrema on this validation set. The evidence supports continued learning of anatomical order in E3 and E5, with a smaller and less consistent benefit for precise vertex retrieval.

[All metrics by update, mean ± sample SD](curve-tables.md) · [Per-seed curves as CSV](per-seed.csv) · [Paired changes after each overlap optimum](post-overlap-optimum.csv) · [Scoring protocol, query weighting and provenance](protocol.md)
