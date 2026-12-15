# Does E5’s late retrieval recovery continue to 30,000 updates?

On the nine reserved validation pairs, E5’s mean Recall@10% rose **1.20 percentage points** from 15,200 to 30,000 updates. The late gain varied by seed. The mean peaked after 15,200 at **53.44% at 25,000**, then ended at **52.58%**. The highest mean on the full checkpoint grid was **59.67% at 2,500**. E2 ended at **50.29%**, down **1.31 points** from 15,200.

| Optimizer updates | E2 Recall@10% | E5 Recall@10% |
| ---: | ---: | ---: |
| 2,500 | 50.76% | 59.67% |
| 7,500 | 50.12% | 50.22% |
| 15,200 | 51.60% | 51.38% |
| 17,500 | 51.00% | 53.14% |
| 20,000 | 51.06% | 51.70% |
| 22,500 | 50.95% | 53.42% |
| 25,000 | 51.09% | 53.44% |
| 27,500 | 50.55% | 52.35% |
| 30,000 | 50.29% | 52.58% |

![Validation Recall at the 10% target budget by optimizer update](recall-10.png)

| E5 seed | 15,200 | 30,000 | Paired change (percentage points) |
| ---: | ---: | ---: | ---: |
| 1234 | 48.17% | 53.83% | +5.66 |
| 42 | 52.79% | 51.23% | −1.56 |
| 2027 | 53.19% | 52.69% | −0.50 |

The full curves use three independently initialized seeds on the same nine pairs. Bands show one sample standard deviation across seeds. E5’s endpoint advantage over E2 was 2.29 percentage points. Over the extension, mean E5 validation BCE rose from 0.723 to 1.078 while mean IoU stayed near 0.56. [Per-seed checkpoint results](per-seed.csv) · [Per-direction measurements](directions.csv) · [Validation curves at every monitoring update](validation-curves.png)

## Historical reproduction check

All six runs started from their historical initial weights and exactly matched their recorded fitting and validation measurements at update zero. The effective configurations matched apart from the budget and filesystem paths. Each run used an NVIDIA A40 and PyTorch 2.3.0+cu121. Through 15,200 updates, manifest hashes, pair order, per-pair exposure counts and supervision counts matched the archived runs.

**The numerical trajectories diverged after initialization.** The first monitored validation comparison at 500 updates differed for every run. All 42 shared periodic checkpoint files differed in both SHA-256 and deserialized training state. At 15,200, the original E5 mean Recall@10% was 54.69%, versus 51.38% in the retraining. The cause of divergence is unresolved. The late changes above are measured within the six new trajectories. This experiment does not establish how the original checkpoint weights would have evolved if resumed. [Checkpoint comparisons](historical-checkpoints.csv) · [Matched curve differences](historical-curves.csv) · [Original experiment](../descriptor-training-progress/README.md)

All six jobs completed 30,000 optimizer updates from scratch. The 78 periodic checkpoint hashes, optimizer counters, scheduler counters and learning rates were verified. Each checkpoint used both directions and the same 13,594 mapped validation queries. The official test set was excluded. Per-run JSON files retain the effective configuration, full curves, checkpoint hashes and original Marvin output paths. Checkpoint binaries are retained on Marvin and under the local ignored weight directory. [Training and scoring protocol](protocol.md) · [Slurm completion records](slurm-accounting.txt)
