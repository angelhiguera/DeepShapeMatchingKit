# Anatomical model: incomplete visual pilot

This is a work in progress: four of the thirteen partial meshes have been inspected independently from their global and individually highlighted packet images. The remaining nine meshes have not been classified. These records are separate from the frozen free-form annotations and should not be treated as a complete pilot.

Categories are head, neck, torso, hindquarters, foreleg, hind leg and tail. The undirected graph edges are head–neck, neck–torso, torso–hindquarters, hindquarters–tail, torso–foreleg and hindquarters–hind leg. A composition records structures visually present together; uncertainty records alternative identities with a null primary. Unknown also has a null primary, including regions without qualifying images. No left/right distinction or surface proportions are assigned.

Across the four completed meshes, 29 of 32 regions have a primary category, 12 are compositions, one is uncertain between foreleg and hind leg, and two are unknown because no selected image qualifies. These are region counts, not surface or vertex coverage. Recurring difficulties include boundaries between trunk and hip or neck, regions that cross anatomical boundaries, and distinguishing limbs on heavily truncated shapes. These are visual hypotheses requiring review.

Each record includes packet and metadata hashes. The validator checks packet integrity, category and relation structure, original IDs, cited views, and qualifying evidence for assigned primary categories using the existing `validated_labels` infrastructure. These checks do not establish anatomical correctness. Run for each completed mesh with the existing environment:

```sh
~/shape-rendering/.venv/bin/python research-results/semantic-overlap/anatomical-model/validate.py MESH
~/shape-rendering/.venv/bin/python research-results/semantic-overlap/anatomical-model/build_review.py
```

The [review index](review/index.html) links selected original global images, highlighted regions and primary-category-colored views. Colors are consistent between meshes; stripes flag compositions and unresolved regions. Image assets and generated recolorings remain under the local `results/semantic_overlap/` directory and are not committed. The source packets must be available to rebuild or display them. No reference labels or earlier free-form annotations were used in these classifications.
