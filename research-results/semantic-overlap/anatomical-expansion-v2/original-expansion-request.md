# Scale anatomical annotation to at least 50 training pairs

Continue our research in DeepShapeMatchingKit, branch experiment/semantic-overlap-rnc.



Our five-pair experiment has validated Anatomical RnC technically, but the training subset is too small to evaluate generalization reliably.



We now want to obtain anatomical supervision for at least 50 distinct undirected training pairs.

## Dataset selection

Inspect the existing training manifest:



docs/research-protocols/manifests/partialsmal-pilot.json



Select additional meshes strategically to maximize the number of complete annotated training pairs while minimizing annotation effort.



Preserve diversity across animal identities, species, ground-truth overlap ranges and degrees of partiality.



Do not select only easy or high-overlap examples.



Report the selected meshes, complete pairs and estimated annotation effort before large-scale preprocessing.



Reserve an identity-disjoint validation subset for subsequent model development. Do not use the official test set for model selection.

## Existing infrastructure

Reuse the existing:

- PartField K=8 preprocessing.
- 26-camera rendering procedure.
- Camera selection and visibility criteria.
- Global multiview packets.
- Individual orange-highlighted region images.
- Anatomical annotation validator.
- HTML review gallery.

Previous anatomical annotations are available under:



research-results/semantic-overlap/anatomical-model/



Preserve those annotations and their provenance.



Use Marvin for missing PartField preprocessing through the existing documented SLURM workflow. Perform local rendering using the existing rendering environment.



Do not redesign the pipeline.

## Visual anatomical annotation

Act as the visual annotator yourself, using native image understanding rather than an external API.



Use the existing seven-node anatomical model:

- head
- neck
- torso
- hindquarters
- foreleg
- hind leg
- tail

Graph edges:

- head — neck
- neck — torso
- torso — hindquarters
- hindquarters — tail
- torso — foreleg
- hindquarters — hind leg

For each region, inspect the global and individual highlighted images and record:

- Original PartField region ID.
- Primary anatomical category.
- Secondary anatomical categories, if present.
- Relation type: single_category, composition, uncertainty or unknown.
- Alternative identities if uncertain.
- Confidence.
- Supporting camera IDs.
- Brief visual justification.

Distinguish anatomical composition from uncertainty.



Do not force a category when evidence is insufficient.



Pay particular attention to forelimb versus hindlimb identity.



Annotate every partial mesh independently. Do not use complete animals, reconstructed animals, other cuts of the same identity or ground-truth correspondences to resolve anatomical ambiguity.

## Execution

Process the selected meshes in resumable batches of approximately 10–15.



Save and validate every annotation immediately.



Record actual annotation time and model configuration.



Use the existing gallery infrastructure to generate compact visual reviews.



Preserve Terra's original annotations separately. Any Astra review or correction must be versioned and must not overwrite previous predictions.



Continue until at least 50 distinct fitting pairs have anatomical annotations on both endpoints, excluding reserved validation pairs.



Report how many of those pairs actually provide informative ordinal supervision.

## Deliverables

- Frozen expanded training manifest.
- Anatomical annotation files.
- Vertex-level coverage statistics.
- Per-pair informative supervision statistics.
- Review gallery.
- Annotation provenance and timing.
- Clearly separated fitting and validation identities.

Preserve all previous experiments.



Do not launch model training or use external paid APIs.



Use dedicated output directories and coordinate Git commits with other active research conversations.
