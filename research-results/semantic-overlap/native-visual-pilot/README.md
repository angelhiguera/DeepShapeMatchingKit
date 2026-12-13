# Independent partial-only visual annotation pilot

Thirteen existing K=8 PartField packets were annotated independently from the partial mesh views. The original annotation JSON files are frozen; `annotation-sha256.txt` records their SHA-256 digests. Human corrections, if any, must be stored separately. No reference annotations or agreement results were consulted in producing the annotations or gallery. The anatomical interpretations remain predictions requiring independent review.

All 13 meshes passed the recorded structural and evidence checks. Of 104 regions, 100 are named, one is ambiguous, and three have insufficient qualifying visibility. Named regions cover 32,972 of 33,938 vertices (97.15%), using the existing area-weighted incident-face assignment. The estimates for the 12 meshes completed in the continuation are about 2–3 minutes each; effort for the first mesh was not measured. Common difficulties included determining limb identity when head or tail was absent and describing regions spanning multiple structures.

Open [the review index](review/index.html) locally. Each mesh page includes the original segmentation packet, a label-colored rendering, original IDs and colors, descriptions, justifications, uncertainty and linked highlighted region views. The label-colored images use the existing selected camera RGB images and integer region masks; exact matching named labels share a color. Unnamed regions use separate colors and explicit status badges. These images do not change the underlying segmentation or annotation.

## Reproduction and data locality

The HTML references the pre-existing local packet and render images under `results/semantic_overlap/`. The recolored PNGs are also generated there and intentionally excluded from Git. On a checkout containing those exact packet and render assets and the existing local rendering environment, run:

```sh
~/shape-rendering/.venv/bin/python research-results/semantic-overlap/native-visual-pilot/build_review.py
```

The builder verifies the frozen annotation hashes, packet hashes, metadata and region inventories before generating pages and recolored views. It does not render meshes or make anatomical decisions. The committed HTML will not display images on a checkout lacking the local packet and render assets. The manifests preserve input packet identifiers, hashes, validation results and approximate effort; the annotation files retain the full original reasoning and supporting cameras. The model identity and reasoning configuration were not exposed in the annotation session.
