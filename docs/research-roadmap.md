# Semantic and anatomical guidance for partial shape matching

## Motivation and evidence

R2 tested an oracle candidate restriction in EchoMatch. On that evaluation,
mean geodesic error fell from 0.0475 to 0.0410 for point matching and from
0.0771 to 0.0615 for functional-map-derived matching. The oracle still made
correspondence errors. Whether a learned overlap mask can recover any of
this gain is an open question.

Two lines proceed independently. Line A isolates the effect of language-guided
training on overlap prediction. Line B tests what the existing feature fields
already encode, including in cases where a partial cut removes most of an
animal. Implementation details and measured pilot results belong in the
[experiment protocol](research-protocols/semantic-overlap-rnc.md).

## A · Controlled overlap experiment

| ID | Question or experiment | Evidence that would answer it |
|---|---|---|
| A1 | Does language supervision improve unseen-shape overlap prediction? | Hold the DPFM-inspired DINO → DiffusionNet → bidirectional attention → overlap head, initialization, training budget and evaluation fixed. Compare BCE with BCE + 0.1 × Group-wise RnC at temperature 0.1. RnC ranks cross-shape regions by cosine similarity of their FG-CLIP names. All semantic inputs are training-only. |
| A2 | Can eight regions be annotated reliably on partial animals? | Freeze version K=8, retain original face labels and vertex order, report coverage per shape, repeated names and explicit abstentions. Review evidence before export. |
| A3 | Does the actual training path work? | On a distinct real training pair, exercise cached DINO and operators, both losses, RnC-only extractor gradients, one optimizer update and annotation-free inference. Measure GPU memory and time. |
| A4 | What ordering does text impose? | Inspect the complete pilot vocabulary cosine matrix, especially foreleg, hind leg, paw and torso. Separate unused vocabulary probes. These similarities describe the supervision signal. |
| A5 | Can annotation scale reproducibly? | Compare approved commercial API, local quantized VLM and cluster open-weight VLM against the same reviewed packets. Measure false naming, reviewer effort, latency, memory and cost. Preserve packet hashes and revisions, approved vocabulary, resume receipts and independent completeness audit. |
| A6 | Does the controlled training improve overlap? | After 255 validated training annotations and strategy approval, compare positive-class IoU, balanced accuracy, precision, recall and descriptor generalization with BCE. Any tuning uses a train-derived validation set disjoint by underlying identity where feasible. Retrain BCE under any changed training split. |
| A7 | Do masks improve matching? | Freeze matcher and use the same test protocol for unrestricted candidates, BCE masks, semantic-RnC masks and oracle masks. Report geodesic error and correct candidates removed by false negatives. |

The supervised rank objective adapts [UniMatch](https://arxiv.org/html/2602.19112v1) to direct segmentation of partial training surfaces.

## B · Existing feature fields

- **B1. PartField mechanism.** The paper samples positives within multi-granularity 2D/3D part proposals and contrasts them with uniform, spatially hard and feature-hard negatives. Relative similarity accommodates nested proposals. The demo samples a shape-conditioned triplane on mesh faces, averages samples and applies adjacency-constrained agglomerative clustering. The paper reports emergent cross-shape consistency without explicit cross-shape supervision. Dense anatomical correspondence under severe cuts is a separate empirical question. [PartField paper](https://arxiv.org/html/2504.11451v1) · [Inference and clustering implementation](https://github.com/nv-tlabs/PartField/tree/373025dbd283bb44cc4a6dc78c99994dbc91de32)
- **B2. Query fields.** Lift face features to original vertices with area-weighted means and normalize. Query head, neck, torso, foreleg, hind leg and tail wherever supported. Compare within-source and target cosine fields on one scale, marking the source, GT and nearest neighbor, including queries outside overlap.
- **B3. Cross-shape retrieval.** Evaluate PartField, frozen DINO, BCE-trained descriptors and eventually auxiliary-supervised descriptors on the same directional maps and vertices. Measure true matches, random and same-region hard negatives, top-1 retrieval, geodesic errors, equivalent-name retrieval, limb confusions and within-region localization. Distinguish species, identities, region coverage and partiality. Comparisons across animals confound cut, pose and species. Isolate cut effects with repeated cuts of an underlying identity.
- **B4. Hierarchy.** Compare K=4, 6, 8 and 12 on matched views. Measure child-to-parent containment, region sizes, visible support, mixed regions and redundant subdivisions. Test whether a small part is recognizable below 5% foreground area. A future independent annotation version may retain, split, merge equivalent siblings or abstain after VLM inspection. Keep K=8 intact.
- **B5. Relational consistency.** Compare sampled off-diagonal entries of normalized Gram matrices on corresponding vertex subsets using value and rank correlations. Stratify within and between regions, across species and under repeated cuts. Preserved internal geometry could support matching even when direct cross-shape feature similarity is weak.

## C · Future controlled supervision experiments

| ID | Intervention | Control and interpretation |
|---|---|---|
| C1 | Use PartField descriptors as input instead of DINO. | Independent input baseline. This changes inference inputs. |
| C2 | Rank the same regions with area-weighted PartField prototype similarities. | Hold partitions, coverage and loss fixed against FG-CLIP RnC. Test the added information in language. |
| C3 | Distill dense PartField features by projected regression, cosine loss, within-shape relational loss or explicit cross-shape relational loss. | Test how much information discretization loses. For normalized student F and teacher P, compare their Gram matrices. Within-shape agreement permits independent rotations across shapes. Evaluate cross-shape alignment separately. |
| C4 | Map regions with uncertainty to a shared quadruped graph and rank by shortest-path distance. | Start with head–neck–shoulder–torso–hip–tail, shoulder–foreleg–front paw and hip–hind leg–hind paw. Compare weighted edges, taxonomy, spatial adjacency, functional similarity, symmetry/laterality, granularity and mixtures with linguistic similarity. Match partitions and coverage against C2 and A. Measure overlap, correspondence and anatomical distance of errors. Nearby errors are a hypothesis, not a consequence guaranteed by RnC. |

## D · Future dense correspondence research

1. **D1, boundary distances.** Distances to several identified anatomical interfaces can distinguish vertices sharing a part. Distinguish anatomical boundaries from cut edges and record absent interfaces.
2. **D2, continuous coordinates.** Test longitudinal ratios such as shoulder distance divided by the sum of shoulder and paw distances, or harmonic coordinates with anatomical boundary conditions. Analyze missing boundaries, equal-coordinate ambiguity, proportions and segmentation errors. Consider auxiliary prediction to remove the need for known interfaces at inference.
3. **D3, geodesic-semantic profiles.** Along a geodesic starting at p compare cosine(f(p), f(γ(t))) or complete feature sequences. Compare landmark-directed paths, reliable matched anchors, multi-direction sets, partial paths and scale normalization. Use true correspondences and within-part hard negatives to test incremental discrimination beyond geodesic distance and feature similarity. This can start with existing fields.
4. **D4, learnable operators.** Study DiffusionNet's heat diffusion, trainable time scales, gradients and pointwise transformations. Compare a center-to-neighborhood area-weighted mean cosine at radius r, learnable radial kernels, multiscale and directional variants against heat diffusion with pointwise interactions, geodesic coordinates and simple pooling. Measure differentiability, discretization stability, runtime and sensitivity to missing geometry before developing an architecture.
5. **D5, matching refinement.** First rerank existing correspondence candidates with profile agreement without training. Explore centered similarity functions and smooth, geodesically weighted path functions as descriptor constraints in a truncated Laplace–Beltrami basis. Thin paths can lose spectral resolution. Equivalent anchors and paths must be discoverable at inference. Integrate operators into a learned matcher only if simpler tests show incremental value.

Use training-derived data for method selection. Keep the official test for fixed evaluations. Report negative results and sampling uncertainty. Preserve experimental versions, seeds, hashes and software provenance. Establish related work before making novelty claims.

### C4 · Five-pair anatomical overlap pilot

The seven-node graph from the thirteen-mesh anatomical pilot now supplies category-level ranks for training. The five complete pairs support a matched BCE versus BCE + anatomical RnC comparison. Four pairs have disjoint eligible categories, which tests the ability to learn ordinal relations without a same-class positive. The smoke test and the matched 50-update comparison are complete. E1 reduced its anatomical loss, but both E0 and E1 predicted zero overlap on the training and held-out masks at the fixed threshold. [Protocol, evidence and reproduction commands](research-protocols/anatomical-overlap-rnc.md)

At 1,000 updates with constant LR 0.001, both arms fit the five training pairs. E0 reached training IoU 0.9693 and E1 reached 0.9355. E1 achieved 95.49% strict anatomical ranking agreement versus E0’s 51.54%. [Training-only curves and fixed-budget comparison](../research-results/semantic-overlap/anatomical-rnc/controlled-1000/README.md)

On the official held-out set, the frozen step-1,000 E0 and E1 checkpoints achieved mean IoU 0.2508 and 0.2253. E1 improved 20 of 50 undirected pairs and degraded 30. [Held-out metrics, overlap bands and paired visualizations](../research-results/semantic-overlap/anatomical-rnc/heldout-1000/README.md)
