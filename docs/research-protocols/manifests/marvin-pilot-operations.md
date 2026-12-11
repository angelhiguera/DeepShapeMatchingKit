# Marvin pilot operations, 8 December 2026

All operations concern the semantic-overlap-rnc pilot. The local client used
the user-authenticated SSH control connection. Below, `P` stands for
`/lustre/scratch/data/s23ahigu_hpc-echomatch/semantic-pilot-v1` and `T`
for the official train directory named in the protocol.

| Operation | Remote commands or effects |
|---|---|
| Connection and discovery | Initial batch-mode SSH failed authentication. After user authentication, ran pwd, ls on PartField, model, demo outputs, the training cache directories and the DeepShapeMatchingKit scripts and network. |
| Read configuration | Read partfield_demo.sbatch and configs/final/demo.yaml. Ran git status and rev-parse in the two checkouts, df on scratch and inspected the feature output path in model_trainer_pvcnn_only_demo.py. |
| Stage pilot | Created P/tools. rsync uploaded partfield_batch.py, partfield_pilot.sbatch, export_annotation.py and partialsmal-pilot.json into that new directory. |
| Run primary pilot | From P/tools, submitted sbatch --parsable partfield_pilot.sbatch P/partfield P/tools/partialsmal-pilot.json. Job 29561582 used one GPU. Module load and virtual environment activation were process-local. |
| Job outputs | P/tools/slurm-29561582.out, a Python bytecode file in P/tools, P/partfield/batch.json and events.jsonl. P/partfield/attempt-* contains staged OBJs. P/partfield/features contains the nine outputs of the batch inference. P/partfield/hierarchies contains levels 1–12. P/partfield/bundles contains the nine verified per-mesh transfer packages. |
| Upstream side effect | Before the stricter path constraint arrived, PartField's Lightning runner used the checkout as its working directory and created ~/PartField/lightning_logs/version_1/hparams.yaml (3,253 bytes). The file was left intact. The updated wrapper uses a per-job experiment working directory and redirects caches and temporary files. |
| Monitor and retrieve | squeue, tail of the pilot log, ls of pilot bundles and demo input, and sacct -j 29561582. rsync downloaded P/partfield/bundles/, batch.json and events.jsonl. Read-only inspection used ls and find by modification time in PartField, cat of partfield/config/__init__.py, and a text search (rg unavailable on login node). A find with sizes under P generated the local results/semantic_overlap/pilot/remote-inventory.tsv. |
| Integration staging | mktemp -d P/integration-XXXXXX created P/integration-vW7xSx. Uploaded real_pair.sbatch, real_pair_step.py and partialsmal-pilot.json there with rsync --ignore-existing. |

## 11 December follow-up

| Operation | Remote commands or effects |
|---|---|
| Authentication | Read-only ssh/hostname and ls probes. The old control session timed out and disconnected. The user established a new session. No SSH settings or keys were edited. |
| Retrieve feature evidence | Read-only rsync with an explicit file list for P/partfield/features and P/partfield/hierarchies. Retrieved nine feature tensors, their companion input PLYs and levels 4/6/8/12. For the original cow, read only the corresponding tensor, PLY and four cluster arrays from ~/PartField/exp_results. A first cow rsync failed on local path expansion; the retry used include filters. All destinations were local. |
| A3 integration | Sent the ten approved NPZs with rsync --ignore-existing to P/integration-vW7xSx/annotations. Submitted real_pair.sbatch for cuts_13_cow_07_cuts_21_dog_09.vts in that directory. Job 29592124 completed. New outputs were real-step-dec11.json, slurm-29592124.out and runtime-29592124 with caches and temporary data. |
| B3/B5 frozen evaluation | mktemp created P/baselines-HZYO5G. rsync --ignore-existing staged frozen_baselines.py, frozen_baselines.sbatch, feature_fields.py, export_annotation.py and the pilot manifest. Submitted one pilot job, 29592125. It read the existing BCE checkpoint and training caches; the dedicated runtime folder contains dino_pairs.csv, bce_pairs.csv and process caches. SLURM output is in the experiment directory. |
| Retrieve and inspect | sacct, tail and find for these jobs. Downloaded the JSON and the two CSV tables. Saved the final file list as local diagnostics/remote-inventory-dec11.tsv. |
| Repeated-cut control | mktemp created P/cut-control-BHbV7m. Staged the two-mesh comparison via rsync --ignore-existing and submitted frozen_baselines.sbatch with --repeated-cut, job 29592131. Status and file inspections used sacct, tail and find. The SSH session expired during retrieval. |

All three computations were submitted through SLURM. The runners set their
working directories, process caches and temporary directories inside the
dedicated pilot directory. Published checkpoints, original meshes and training
cache files were read only. The temporary view uses private symlinks to
precomputed entries and prevents on-demand feature recomputation.

After the user reopened the session, a read-only sacct/tail/find check confirmed job 29592131 completed in 21 seconds. rsync downloaded only dino_same_identity.json and bce_same_identity.json. The final file list is in local diagnostics/cut-control-final.txt.
