"""Validate anatomical-model annotations against frozen packet and selection evidence."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'scripts/semantic_overlap'))
from export_annotation import digest, validated_labels

CATEGORIES = {'head', 'neck', 'torso', 'hindquarters', 'foreleg', 'hind leg', 'tail'}

# Path-parameterized copy of the pilot validator for isolated outputs.
def validate_files(name, annotation, meta_path, packet, dest):
    packet_info = json.loads((packet / 'packet.json').read_text())
    meta = json.loads(meta_path.read_text())
    assert digest(meta_path) == packet_info['metadata_sha256']
    assert all(digest(packet / p) == h for p, h in packet_info['hashes'].items())
    ann = json.loads(annotation.read_text())
    assert ann['mesh'] == name and len(meta['views']) == 26 and len(meta['regions']) == 8
    assert ann['metadata_sha256'] == digest(meta_path) and ann['packet_sha256'] == digest(packet / 'packet.json')
    ids = [r['partfield_id'] for r in meta['regions']]
    proxy = []
    for r in ann['regions']:
        primary, secondary, alt, rel = r['primary'], r['secondary'], r['alternatives'], r['relation']
        assert primary is None or primary in CATEGORIES
        assert len(secondary) == len(set(secondary)) and set(secondary) <= CATEGORIES - {primary}
        assert len(alt) == len(set(alt)) and set(alt) <= CATEGORIES
        assert r['confidence'] in ('high', 'medium', 'low') and r['justification'].strip()
        assert ((rel == 'single_category' and primary and not secondary and not alt) or
                (rel == 'composition' and primary and secondary and not alt) or
                (rel == 'uncertainty' and primary is None and not secondary and len(alt) >= 2) or
                (rel == 'unknown' and primary is None and not secondary and not alt))
        proxy.append({'partfield_id': r['partfield_id'], 'status': 'named' if primary else 'ambiguous',
                      'label': primary, 'views': r['views']})
    validated_labels({'regions': proxy}, meta, ids)
    result = {'mesh': name, 'annotation_sha256': digest(annotation),
              'packet_sha256': digest(packet / 'packet.json'), 'regions': len(ids),
              'primary_assigned': sum(r['primary'] is not None for r in ann['regions']),
              'composition': sum(r['relation'] == 'composition' for r in ann['regions']),
              'uncertainty': sum(r['relation'] == 'uncertainty' for r in ann['regions']),
              'unknown': sum(r['relation'] == 'unknown' for r in ann['regions']), 'valid': True}
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(result, indent=2) + '\n')
    return result
