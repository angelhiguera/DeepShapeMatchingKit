# Expanded anatomical comparison protocol

All split membership, anatomy, graph distances, inclusion rules and supervision arrays come from expansion commit `5afd770`. The [frozen dataset](../anatomical-expansion-v1/README.md) contains the identity lists and annotation provenance. The training runner verified the official training map inventory against the frozen pilot manifest and used only pairs for which **both** identities are in the fitting list. The data loader checked the selected geometry, map and vertex annotation hashes. The 24 fitting identities contribute 94 undirected training pairs across 165 meshes. The 50 annotated pairs use 77 of these meshes. All nine validation pairs use the separate five reserved identities and 18 meshes. Only the official train data directory was mounted into the jobs.

| Arm | Natural sampling population | Training objective |
| --- | --- | --- |
| E0 | 50 annotated pairs | BCE |
| E1 | Same 50 pairs | BCE plus anatomical RnC on eligible vertices |
| E2 | All 94 eligible official training pairs | BCE |
| E3 | Same 94 pairs | BCE on all 94, plus anatomical RnC on the 50 annotated pairs when eligible |

## Training and evaluation

The network is the existing SemanticOverlapNet with feature dimension 128 and four attention heads. Every update uses one undirected pair and averages the two directional vertex-wise BCE losses. The validated anatomical loss groups all eligible vertices by anatomical category across original PartField regions. It sums exponential similarities within each target category, ranks by shortest-path distance on the frozen seven-node graph, keeps equal distances in the denominator, and weights the two directions equally. The temperature is 0.1 and the auxiliary coefficient is 0.1. Mixed, uncertain, unknown and excluded vertices participate in BCE.

Each arm initializes from seed 1234 and uses AdamW with betas (0.9, 0.99) and weight decay 0.01. The learning rate is 0.001 for updates 1 through 7,600 and 0.0005 for updates 7,601 through 15,200. The latter boundary is the previous full-data schedule's 25 epochs × 304 directional samples. Each arm uses the original EnlargedSampler with ratio one on sorted undirected pairs. Its private shuffling generator seeds from the one-based epoch index, as in the repository trainer. The final epoch stops at the fixed update count. Each run records the initial network digest and the SHA-256 digest of the sequence of newline-delimited sample keys. Matched arms have identical sample order and exposure counts. Validation runs in evaluation mode with the training random generator state preserved.

Metrics are evaluated at initialization, every 500 updates and at 15,200. Each directional mask has equal weight in IoU, BCE, balanced accuracy, precision, recall, AUROC, average precision and predicted positive fraction. Classification uses logits strictly above zero. Anatomical RnC is the unweighted symmetric diagnostic averaged over the 50 annotated fitting pairs or nine validation pairs, including zero-loss examples. Strict ranking pools eligible anchor and ordered category comparisons across both directions. A comparison is correct when the closer category has strictly larger summed mass. Gradient diagnostics differentiate the split-mean losses over the trainable feature extractor at 0, 7,500 and 15,200 updates. Periodic checkpoints contain network, optimizer and scheduler state every 2,500 updates plus the fixed endpoint. The reported endpoint was specified before launch.

## Reproduce on Marvin

From the repository root, create a fresh dedicated scratch directory and stage the same modules and frozen arrays. These commands assume the documented Marvin SSH login, existing virtual environment, SLURM account and official training feature caches.

```bash
work=$(ssh marvin 'mktemp -d /lustre/scratch/data/s23ahigu_hpc-echomatch/semantic-pilot-v1/expanded-rnc-XXXXXX')
ssh marvin "mkdir -p '$work/code'"
rsync -arR --exclude=__pycache__ --exclude=.DS_Store \
  datasets/ losses/ metrics/ models/ networks/ utils/ \
  scripts/semantic_overlap/{anatomy.py,anatomical_diagnostic.py,expanded_rnc.py,expanded_rnc.sbatch} \
  options/semantic_overlap/train/anatomical_e1.yaml \
  docs/research-protocols/manifests/partialsmal-pilot.json \
  research-results/semantic-overlap/anatomical-expansion-v1/{manifest.json,pair-supervision.json,vertices} \
  "marvin:$work/code/"
ssh marvin "cd '$work' && sbatch --wait --time=00:07:00 code/scripts/semantic_overlap/expanded_rnc.sbatch smoke"
```

After a successful smoke job, submit the four arms from the same directory.

```bash
for arm in E0 E1 E2 E3; do
  ssh marvin "cd '$work' && sbatch --job-name=expanded-$arm code/scripts/semantic_overlap/expanded_rnc.sbatch $arm"
done
```

The [smoke record](smoke.json) covers all 94 fitting pairs and nine validation pairs. It records individual gradient checks on an informative annotated pair, an annotated pair without eligible targets, and an unannotated pair. It also checks that removing anatomical IDs, overlap targets and correspondence metadata gives identical network outputs.

The executed scratch directory was `/lustre/scratch/data/s23ahigu_hpc-echomatch/semantic-pilot-v1/expanded-rnc-w7tUQk`. The smoke job was 29604232. E0 through E3 used 29604235 through 29604238 respectively, each with one A40, four CPUs and 12 GiB of host memory. Checkpoints and all intermediate directional validation records are in each arm's `results` directory on Marvin. The local evidence contains all aggregate learning curves, the endpoint directional records on both splits, job accounting, and checksums for the checkpoint binaries. The checkpoint binaries were also copied to the local ignored directory `results/semantic_overlap/anatomical-expanded-15200/<arm>/` and independently hashed against the training receipts. The 28 files remain outside Git. Marvin scratch files are subject to cluster retention.

To rebuild the figures and tables locally, from the repository root in an environment with Matplotlib run

```bash
python scripts/semantic_overlap/report_expanded_rnc.py research-results/semantic-overlap/anatomical-expanded-15200
# Also verify all 28 binaries when the local checkpoint copy is available.
python scripts/semantic_overlap/report_expanded_rnc.py research-results/semantic-overlap/anatomical-expanded-15200 \
  --checkpoints results/semantic_overlap/anatomical-expanded-15200
```
