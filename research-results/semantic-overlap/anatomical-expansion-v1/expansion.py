"""Validate visual records and measure frozen fitting/validation supervision."""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import trimesh

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
LOCAL = ROOT / 'results/semantic_overlap' / OUT.name
ORIGINAL = OUT.parent / 'anatomical-model'
TRAIN = ROOT / 'results/semantic_overlap/upstream-partialsmal/PARTIALSMAL/train'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts/semantic_overlap'))
from scripts.semantic_overlap.prepare_anatomical_subset import checked, direction_stats, vertex_labels
from scripts.semantic_overlap.anatomy import CATEGORIES, EDGES, DISTANCES
from export_annotation import digest, verify_order
from validate_anatomy import validate_files


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n')
    tmp.replace(path)


manifest = read(OUT / 'manifest.json')
old_entries = {e['mesh']: e for e in read(OUT.parent / 'native-visual-pilot/manifest.json')['entries']}
batches = {name: LOCAL / f'batch-{i:02}' for i, batch in enumerate(manifest['annotation_batches'], 1)
           for name in batch['selected']}


def paths(name):
    if name in manifest['original_annotations']:
        rec = manifest['original_annotations'][name]
        annotation = ROOT / rec['path']
        checked(annotation, rec['sha256'])
        e = old_entries[name]
        return annotation, ROOT / e['metadata'], ROOT / e['packet']
    base = batches[name] / 'local' / name
    return OUT / 'annotations/native-v1' / f'{name}.json', base / 'render/metadata.json', base / 'packet'


def validate(name):
    ap, mp, packet = paths(name)
    return validate_files(name, ap, mp, packet, OUT / 'validation' / (name + '.json'))


def summarize(output=OUT, selection=manifest, resolve=paths, verify=validate):
    checked(ROOT / selection['source'], selection['source_sha256'])
    checked(output / 'manifest.json', read(output / 'provenance.json')['manifest_sha256'])
    meshes = {}
    totals = {split: Counter() for split in selection['pairs']}
    summary = {}
    for name, spec in selection['meshes'].items():
        ap, mp, packet = resolve(name)
        if not ap.is_file():
            continue
        validation = verify(name)
        ann, meta = read(ap), read(mp)
        ply, labels = Path(meta['mesh']), Path(meta['labels'])
        checked(ply, meta['mesh_sha256'])
        checked(labels, meta['labels_sha256'])
        off = TRAIN / 'shapes' / (name + '.off')
        checked(off, spec['off_sha256'])
        mesh = trimesh.load(ply, process=False)
        verify_order(trimesh.load(off, process=False), mesh)
        regions, categories = vertex_labels(mesh, np.load(labels), ann['regions'], meta['selection']['regions'])
        eligible = Counter(CATEGORIES[int(c)] for c in categories if c >= 0)
        counts = Counter(unassigned=int(np.sum(regions < 0)))
        evidence = {r['partfield_id']: r for r in meta['selection']['regions']}
        for row in ann['regions']:
            rid, kind = row['partfield_id'], row['relation']
            if kind == 'single_category':
                kind = 'high_single' if row['confidence'] == 'high' else 'other_single'
            if kind == 'unknown':
                kind = 'unknown_with_qualifying_view' if any(i['qualified'] for i in evidence[rid]['images']) else 'insufficient_visibility'
            counts[kind] += int(np.sum(regions == rid))
        assert sum(counts.values()) == spec['vertices'] == len(categories)
        assert counts['high_single'] == sum(eligible.values())
        archive = output / 'vertices' / (name + '.npz')
        archive.parent.mkdir(exist_ok=True)
        if not archive.exists():
            np.savez_compressed(archive, vertex_partfield_ids=regions, anatomical_ids=categories)
        with np.load(archive) as data:
            np.testing.assert_array_equal(data['vertex_partfield_ids'], regions)
            np.testing.assert_array_equal(data['anatomical_ids'], categories)
        split = spec['split']
        meshes[name] = dict(split=split, vertices=len(categories), coverage=counts, eligible_categories=eligible,
                            annotation=str(ap.relative_to(ROOT)), annotation_sha256=validation['annotation_sha256'],
                            packet_sha256=validation['packet_sha256'], metadata=str(mp.relative_to(ROOT)),
                            metadata_sha256=digest(mp), vertex_archive_sha256=digest(archive))
        totals[split].update(counts)
    splits = {}
    for split, pairs in selection['pairs'].items():
        results = []
        all_counts = Counter()
        for row in pairs:
            names = row['meshes']
            if not all(name in meshes for name in names):
                results.append(dict(meshes=names, status='pending'))
                continue
            dirs = []
            for direction in row['directions']:
                source, target = direction['source'], direction['target']
                checked(TRAIN / 'maps' / direction['map'], direction['sha256'])
                stats = direction_stats(meshes[source]['eligible_categories'], meshes[target]['eligible_categories'],
                                        meshes[source]['vertices'])
                target_groups = meshes[target]['eligible_categories']
                # The pilot's trivial bucket includes empty and singleton targets.
                # Preserve the frozen helper and distinguish the two in this report.
                for field in ('counts', 'fractions_of_eligible', 'fractions_of_all_vertices'):
                    value = stats[field].pop('trivial')
                    stats[field]['single_target'] = value if len(target_groups) == 1 else 0
                    stats[field]['no_target'] = value if not target_groups else 0
                dirs.append(dict(source=source, target=target, target_categories=target_groups, **stats))
                all_counts.update(stats['counts'])
            results.append(dict(meshes=names, status='validated', directions=dirs,
                                informative=any(d['counts']['informative'] for d in dirs)))
        selected_names = sorted({n for pair in pairs for n in pair['meshes']})
        if all(n in meshes for n in selected_names):
            loader_meshes = {n: dict(vertices=meshes[n]['vertices'], off_sha256=selection['meshes'][n]['off_sha256'],
                                     archive_sha256=meshes[n]['vertex_archive_sha256'],
                                     annotation_sha256=meshes[n]['annotation_sha256']) for n in selected_names}
            loader_pairs = [dict(meshes=p['meshes'], sample_map=p['directions'][0]['map'],
                                 directions=p['directions']) for p in pairs]
            write(output / 'vertices' / (split + '.json'),
                  dict(split=split, selection_sha256=digest(output / 'manifest.json'), categories=CATEGORIES,
                       edges=EDGES, distances=DISTANCES, meshes=loader_meshes, pairs=loader_pairs))
        splits[split] = results
        summary[split] = dict(selected_pairs=len(results), annotated_pairs=sum(r['status']=='validated' for r in results),
                              informative_pairs=sum(r.get('informative',False) for r in results),
                              ordinal_in_both_directions=sum(all(d['counts']['informative']>0 for d in r['directions'])
                                                             for r in results if r['status']=='validated'),
                              directional_anchor_counts=all_counts, coverage=totals[split])
    write(output / 'coverage.json', dict(categories=CATEGORIES, edges=EDGES, distances=DISTANCES, meshes=meshes))
    write(output / 'pair-supervision.json', splits)
    write(output / 'summary.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    summarize()
