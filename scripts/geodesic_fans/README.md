# Inspect one geodesic fan on PartialSMAL

This offline experiment asks what a directional profile can tell us about a vertex on **one partial mesh**. It shows anatomical regions and local displacements along the same paths. It does not compute matches, train a model or predict overlap.

## Run locally

Open `index.html` in a modern browser with `geometry.js` and `viewer.js` beside it. Choose an existing `PartialSMAL_topK_geodesicas.html` or `Correspondencias · PartialSMAL.html` from the [previous experiment](https://github.com/angelhiguera/DeepShapeMatchingKit/tree/experiment/dino-reciprocal-overlap/scripts/reciprocal_overlap). The viewer reads the JSON in the report locally, without executing the report. It selects `cuts_4_wolf_03` if present, otherwise the first mesh. You can also load a single mesh JSON.

For a self-contained HTML file with that example already loaded, run this from the repository root with Python 3.9 or later. Set the input path to your copy of the report. Choose a new path for the output.

```sh
python3 scripts/geodesic_fans/bundle.py \
  "$HOME/Downloads/PartialSMAL_topK_geodesicas.html" \
  "$HOME/Downloads/PartialSMAL_visor_geodesico_lobo.html"
```

Pass `--mesh NAME` to embed a different mesh. No packages, network connection or server are required. The bundle copies only `name`, `xyz`, `faces` and `label`. It omits DINO, pair information, ground-truth matches and overlap. Keep the report, dataset, bundled viewer and exported CSVs outside the public repository.

## First inspection

Click a visible vertex or enter its zero-based index. Drag the mesh to rotate it. **Centrar** looks towards the vertex along its normal and zooms in. **Ver a través** displays hidden paths as dashed lines. Choose a direction and a sample on the polar plot, then follow the yellow marker on the surface and the vertical cursor on the chart. The first direction points up in the plot and angles increase counterclockwise. This convention is independent of the camera.

The examples use the validation wolf 03, cut 4. Direction and sample numbers start at 1. The radius is 20% of this cut's bounding-box diagonal, with 32 directions and 16 samples each. These long paths are deliberate for inspecting the anatomy. Try 1–4% for a more local view.

| Example | Vertex | Direction | What to look for |
| --- | ---: | ---: | --- |
| Pata hacia torso | 888 | 3 | The label switches from foreleg to torso at sample 10. |
| Subir por la pata | 888 | 6 | All samples are labelled foreleg. The end point is nearly a full path length from the origin. |
| Rodear la pata | 888 | 30 | Same labels and arc length, yet the end point nearly returns to the origin. |
| Llegar al borde | 141 | 21 | Only eight samples exist. Select sample 9 to inspect missing data. |
| Desde la grupa | 128 | 29 | The path enters the tail at sample 12. |

## Computation and conventions

The starting point is [Zelinka and Garland, *Similarity-Based Surface Modelling Using Geodesic Fans*](https://mgarland.org/files/papers/geodesic_fans_sgp2004.pdf#page=4). The triangle tracing, treatment of boundaries, choice of initial frame and semantic signal below describe this implementation.

- Vertices use three little-endian float32 coordinates, faces use three little-endian uint16 indices and labels use one int8 per vertex. Each array in the JSON is base64 encoded. Labels 0–6 mean head, neck, torso, rump, foreleg, hind leg and tail respectively. A value of −1 means unlabelled.
- Each interior one-ring is unfolded into angular sectors. Equal polar steps are mapped back using the sum of the incident face angles. The first sector starts at the lowest-index neighbour for a closed ring or the first boundary edge for an open ring. The first ray is offset by 3/8 of an angular step to avoid following an edge. Changing the number of directions also changes that offset. Directions are local, without anatomical alignment.
- At an open ring with total angle below a full turn, rays in the missing sector immediately hit the boundary. An open ring exceeding a full turn uses the full available angle. A path crosses each edge by unfolding the next triangle. Its length is the travelled arc, which can exceed the shortest surface distance to its end point.
- Given radius R and m samples, the j-th sample is at jR/m, starting with j = 1. Barycentric coordinates give a continuous position. The label comes from the vertex with largest barycentric weight. The surface renderer uses the same label rule.
- The initial normal n is area-weighted. Projecting the initial face direction into its tangent plane and normalising it gives t. The lateral axis is b = t × n. For a sample q and origin p, the three values are the dot products of q − p with t, b and n. The frame stays fixed along that direction.
- The chart reports percentages of the **partial mesh's** axis-aligned bounding-box diagonal. The coordinates panel and CSV use original units for positions, arc lengths and projections. When comparing different cuts, a fixed percentage need not represent the same anatomical scale.

The CSV contains a row per requested sample of every direction. A real sample with unknown anatomy has `valid=1` and `label=-1`. Missing samples have `valid=0` and empty position, label and projection fields. The `stop` column records the whole path's termination reason. `limit` means the requested length was reached, `boundary` means an open edge or an outward direction, and `singular` flags an ambiguous interior vertex hit or a numerical failure.

Use consistently oriented, nondegenerate triangular meshes with a single connected fan at each vertex. Exact paths through a cone vertex can be ambiguous. This viewer has no way to infer the missing surface beyond a cut.

## Tests

Use Node.js 18 or later. The first command checks a plane, a 90° fold, rigid motion, boundaries and invalid inputs. The second additionally checks every vertex in a local bundle and the five wolf examples when applicable.

```sh
node scripts/geodesic_fans/test.cjs
node scripts/geodesic_fans/test.cjs "$HOME/Downloads/PartialSMAL_visor_geodesico_lobo.html"
```
