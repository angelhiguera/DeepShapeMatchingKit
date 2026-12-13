"""Summarize vertex-weighted classifications and annotated training pairs."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
import trimesh
from validate import ROOT, OUT, PILOT, digest
from export_annotation import vertex_regions

entries=json.loads((PILOT/'manifest.json').read_text())['entries']
pilot=json.loads((ROOT/'docs/research-protocols/manifests/partialsmal-pilot.json').read_text())
meshes={}; totals=Counter()
for e in entries:
 name=e['mesh']; meta=json.loads((ROOT/e['metadata']).read_text()); ann=json.loads((OUT/'annotations'/f'{name}.json').read_text()); rows={r['partfield_id']:r for r in ann['regions']}
 ply=Path(meta['mesh']); labels=Path(meta['labels']); assert digest(ply)==meta['mesh_sha256'] and digest(labels)==meta['labels_sha256']
 mesh=trimesh.load(ply,process=False); raw=np.load(labels,allow_pickle=False); ids,winners=vertex_regions(mesh,raw)
 assert len(mesh.vertices)==pilot['meshes'][name]['vertices'] and set(ids)==set(rows)
 counts=Counter(); eligible=Counter(); selection={r['partfield_id']:r for r in meta['selection']['regions']}
 for i,rid in enumerate(ids):
  row=rows[int(rid)]; n=int((winners==i).sum()); rel=row['relation']
  key=('high_single' if row['confidence']=='high' else 'other_single') if rel=='single_category' else (('insufficient_visibility' if not any(im['qualified'] for im in selection[int(rid)]['images']) else 'unknown_with_qualifying_view') if rel=='unknown' else rel)
  counts[key]+=n
  if key=='high_single': eligible[row['primary']]+=n
 counts['unassigned']+=int((winners<0).sum()); assert sum(counts.values())==len(mesh.vertices)
 totals.update(counts); meshes[name]={'vertices':len(mesh.vertices),'coverage':dict(counts),'eligible_categories':dict(sorted(eligible.items()))}
pairs=[]; seen=set()
for direction in pilot['directions']:
 a,b=direction['source'],direction['target']; key=tuple(sorted((a,b)))
 if a not in meshes or b not in meshes or key in seen: continue
 seen.add(key); ac=meshes[a]['eligible_categories']; bc=meshes[b]['eligible_categories']; shared=sorted(set(ac)&set(bc))
 pairs.append({'a':a,'b':b,'a_eligible':ac,'b_eligible':bc,'shared_categories':shared,'a_shared_vertices':sum(ac[c] for c in shared),'b_shared_vertices':sum(bc[c] for c in shared)})
out={'definition':'Each vertex assigned to an original PartField region by area-weighted incident-face vote. Eligibility: high-confidence single-category regions only. Shared counts include only categories present on both meshes; no correspondence maps are read.', 'totals':dict(totals),'total_vertices':sum(m['vertices'] for m in meshes.values()),'meshes':meshes,'pairs':pairs}
(OUT/'coverage.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({'totals':out['totals'],'total_vertices':out['total_vertices'],'pairs':pairs},indent=2))
