# Inspecting overlap prediction errors

Download or copy **[viewer.html](viewer.html)** and open it directly in a WebGL-enabled browser. The single file contains the meshes, masks, fresh model probabilities and renderer. It works offline without Python or a server.

Select any of the nine reserved validation pairs. Each row shows all vertices of one mesh, with the other mesh as its partner. Use the left and right menus to compare the ground truth, E2/E5 probabilities or E2/E5 errors on identical geometry. Drag, zoom or pan either view to move both cameras in that row. The two rows can be oriented independently. Each model view shows its archived IoU for that direction.

- **Errors.** Green marks true positives, light gray true negatives, red false positives and orange false negatives. Each fragment of a triangle takes the category of the corner with the largest barycentric weight, keeping each vertex's errors visible as discrete patches. Subtle face shading conveys geometry.
- **Probabilities.** Both models use the same continuous 0–1 scale. The surface interpolates the original vertex probabilities within each triangle.
- **Ground-truth boundary.** The toggle draws the original mesh edges whose two endpoints have different binary overlap labels. Only visible edges appear. The overlay uses the overlap masks alone.

[Static six-view comparisons and qualitative observations for all nine pairs](sheets/README.md)

## Reproduce the export

Run from the repository root in the shape-matching evaluation environment with the frozen validation caches and original checkpoints available.

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 \
  python -m scripts.semantic_overlap.export_overlap_viewer
```

The exporter verifies the manifest, original meshes, directional maps, DINO and diffusion caches and checkpoint hashes. It runs the complete pair-conditioned overlap network in CPU evaluation mode on each frozen pair. The source mask comes from its directional map. A nonnegative entry denotes overlap. All **44,698 vertices across 18 mesh directions** are included, including the same-identity pair and vertices without anatomical annotations. The export retains the evaluation mesh coordinates, connectivity, ordering and float32 sigmoid probabilities. The camera centers and uniformly scales the displayed geometry.

| Model | Original checkpoint under `results/semantic_overlap/` | SHA-256 |
|---|---|---|
| E2 | `anatomical-expanded-15200/E2/step-15200.pth` | `dff6027bd9cc1f8c715f70a813c4eb96e2305511cccba012b959cb2aa3460c84` |
| E5 | `e5-full-anatomical/1234/step-15200.pth` | `1736e27f50f6e131c068c707437f4e7cf9c841a47d0853e5deb5f50a3f37e7e7` |

Both checkpoints use seed 1234. For both networks, thresholding the exported float32 probability strictly above 0.5 reproduced the evaluator's logit > 0 decision at every vertex. The rerun matched all 36 archived directional IoUs and predicted-positive fractions exactly. Binary cross-entropy agreed within absolute tolerance 0.00001 and relative tolerance 0.00002. The archives contain directional summaries, so verification against the original GPU evaluation is at that level. [E2 archived evaluation](../anatomical-expanded-15200/E2/validation-15200.json) · [E5 archived evaluation](../e5-full-anatomical/1234/validation-15200.json) · [Exporter](../../../scripts/semantic_overlap/export_overlap_viewer.py) · [Viewer template](../../../scripts/semantic_overlap/overlap_viewer.html)
