# Identity-level semantic annotation from PartialSMAL training geometry

**Feasibility decision, 13 December 2026.** The 255 required training cuts can receive labels from **29 reconstructed identity surfaces**, one per animal. A leave-one-cut-out geometry check found a unique exact match for every required vertex and independently witnessed every required triangle in another cut. This supports 29 surface-painting tasks plus QA across the cuts. It does not certify the numbering or completeness of the original SMAL meshes, or the correctness of anatomical labels that have yet to be painted.

## Availability and generation

On Marvin, the code is in `~/DeepShapeMatchingKit`. The adjacent `~/data` contains a single symlink, `PARTIALSMAL`, pointing to `/lustre/scratch/data/s23ahigu_hpc-echomatch/gc-ppsm/PARTIALSMAL`. Its train directory contains shapes, pair maps, DINO and diffusion caches. The config in `options/ulrssm/train/smal.yaml` names `../data/SMAL_r/`, but that directory is absent. A filename search in the code checkout, home projects, PartField and EchoMatch scratch found no candidate SMAL/SMAL_r directory, sampled uncut identity filenames or partial_to_full index files. This is a scoped inventory, not a claim about all Marvin storage.

The local pinned release's train tree contains cut OFF files and pairwise VTS files. Its separate example data directory lists two cat meshes. The processing scripts are for downsampling and lifting the matching solution. The archive inspected here supplies neither the exact 29 verified uncut originals nor a documented original-index vector for each cut. The SMAL model and the separate full-shape SMAL_r distribution are leads if original numbering later becomes important. An issue reports a broken SMAL_r download link; even a recovered candidate would require verification of identity, remeshing, centering and connectivity. [Pinned release](https://github.com/vikiehm/gc-ppsm/tree/589b7710d0187583b413acb78e36b70bbf0051ef) · [SMAL project](https://smal.is.tue.mpg.de/) · [SMAL_r distribution](https://github.com/dongliangcao/Unsupervised-Learning-of-Robust-Spectral-Shape-Matching) · [Download issue](https://github.com/dongliangcao/Unsupervised-Learning-of-Robust-Spectral-Shape-Matching/issues/12)

Ehm et al. describe remeshing and 26 cuts per shape. Their supplement describes mean-centering, planes through the origin with normal components in {-1, 0, 1} excluding the zero vector, triangle removal and retention of the largest connected component. It also describes vertex duplication for manifoldness. These details explain why overlapping cuts can preserve exact faces and why naïve XYZ welding or local row-number matching is unsafe. The audit read geometric data exclusively from the official PartialSMAL **train** split. [Paper](https://openaccess.thecvf.com/content/CVPR2024/papers/Ehm_Partial-to-Partial_Shape_Matching_with_Geometric_Consistency_CVPR_2024_paper.pdf) · [Supplement, sections 7–8](https://openaccess.thecvf.com/content/CVPR2024/supplemental/Ehm_Partial-to-Partial_Shape_Matching_CVPR_2024_supplemental.pdf)

## Exact correspondence evidence

All 754 available train OFFs belong to the same 29 identities as the 255 manifest-required cuts (8 cows, 9 dogs, 4 foxes, 5 lions and 3 wolves). Each identity has 26 released cuts. Of 1,086 pairs of required cuts within an identity, 1,045 share at least one exact vertex and 1,043 share an exact face. For none of the 29 animals does a single released cut contain every required vertex. Multiple complementary cuts supply the annotation surface.

Within an identity, key each position by its three stored OFF coordinate values. For each vertex, record the ordered coordinate pair of the other two corners of each incident triangle in cyclic order. At a shared position, join observations when they share an identical oriented triangle corner; disjoint incident triangle fans retain separate indices. Build a deterministic lookup in original cut row order. No radius, rounding, nearest-neighbour search or pose alignment enters the match.

For each required cut in turn, remove **all** its corner observations. Require its incident triangle fan to fit exactly one remaining component at the same coordinate, and check that component resolves to a unique index on the combined surface. Separately count ordered triangles present in other cuts, allowing cyclic rotations but preserving winding. These checks are stronger than constructing a union and looking each input up in itself.

| Train-only measurement | Result |
|---|---:|
| Required vertex occurrences with a unique held-out match | 650,278 / 650,278 |
| Required oriented triangle occurrences witnessed in another cut | 1,275,849 / 1,275,849 |
| Required vertex rows at coordinates duplicated somewhere in that identity's cuts | 2,258 |
| Required cut rows collapsing onto another row of the same cut under the topology-aware map | 0 |
| Union across all 26 cuts per identity | 151,170 vertices and 302,222 faces in total |
| Subset actually needed by the 255 cuts | 151,083 vertices and 301,850 faces |
| Unions with zero boundary edges | 27 / 29 |
| Edges incident to more than two faces after merging | 0 |

The cow_01 and dog_03 unions each have three boundary edges. All observed required geometry is still covered. Leave those small boundaries visible and unfilled. An exact label transfer to the released cuts does not require inventing absent surfaces. All resulting indices are reconstructed, identity-local IDs. The audit verifies the geometry lookup; it cannot detect an anatomical painting error or certify correspondence to an unseen original.

Of 304 directional training VTS files, only eight link cuts of the same identity. Across their 6,624 nonnegative entries, 6,554 point to identical stored XYZ and 6,536 agree with the topology-aware identity index. For example, cuts_3_cow_02 → cuts_6_cow_02 has 316 mapped rows and only 298 exact coordinate matches. The supplied VTS targets index the other partial mesh and can even disagree on a coincident vertex. They cannot serve as original vertex IDs.

## Use alongside the existing K=8 partitions

Paint the coarse anatomy on each identity surface in full-body context. Keep an explicit unknown/boundary mask. Map the label and mask back to each original partial OFF row through its exact identity index. Save this dense evidence independently of the PartField segmentation and record the identity surface, label version and source checksums.

For the existing region export, reuse the production area-weighted face-to-vertex assignment. Within each of the eight original PartField IDs, tabulate labelled support, unknown support and the distribution of anatomical names. A coherent region can receive one reviewed name; a genuinely mixed or poorly supported region can remain ambiguous. Keep the purity and coverage measurements, and calibrate any automatic acceptance threshold on reviewed examples. Preserve distinct IDs even when they take the same name. The existing per-region text embedding and training loader contract can then be used without changing a loss. [Exporter](../../scripts/semantic_overlap/export_annotation.py) · [Loader](../../datasets/semantic_partialsmal_dataset.py)

Full-context transfer and partial-image recognition answer different questions. A cut may show too little to identify the front/rear limb from that cut alone even when its location on the parent surface is clear. Store geometric visibility, partial-view ambiguity and full-context semantic confidence separately. Any comparison retaining the original pilot visibility gate can apply it explicitly at export. Keep the VLM references and predictions as their own protocol.

**Next validation.** Before painting 29 animals, paint one identity with distinguishable front/rear limbs, overlay the transferred labels on contrasting cuts, and inspect coincident vertices, anatomical boundaries and mixed K=8 regions. The fox already reviewed in the partial-only protocol provides a concrete comparison. The present audit produced measurements only, with no annotation export, model run, new dataset download or change to the existing annotations.

## Reproduction

Run the [read-only audit](../../scripts/semantic_overlap/audit_identity_transfer.py) from the repository root with the local rendering Python environment. It processes one animal at a time and writes a new counts file. The [per-identity measurements and VTS comparisons](../../research-results/semantic-overlap/identity-transfer-feasibility/train-audit.json) accompany this report.

```bash
~/shape-rendering/.venv/bin/python scripts/semantic_overlap/audit_identity_transfer.py \
  --train results/semantic_overlap/upstream-partialsmal/PARTIALSMAL/train \
  --manifest docs/research-protocols/manifests/partialsmal-pilot.json \
  --out /tmp/partialsmal-identity-audit.json
```
