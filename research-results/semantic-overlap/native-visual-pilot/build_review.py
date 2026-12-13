"""Build local review pages and label-colored images from frozen annotations and renders.

Run from any directory with the existing shape-rendering Python environment.
Only the HTML and this script are versioned; derived PNGs live under results/.
"""
import hashlib
import html
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[3]
PILOT = Path(__file__).resolve().parent
REVIEW = PILOT / 'review'
DERIVED = ROOT / 'results/semantic_overlap/native-visual-pilot/review'
COLORS = [(31,119,180),(255,127,14),(44,160,44),(214,39,40),(148,103,189),
          (140,86,75),(227,119,194),(127,127,127),(188,189,34),(23,190,207)]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def link(path):
    return html.escape(os.path.relpath(path, REVIEW), quote=True)

def esc(value):
    return html.escape(str(value))

def write(path, content):
    path.write_text(content, encoding='utf-8')

def sheet(entry, annotation, meta, colors):
    render = (ROOT / entry['metadata']).parent
    images = []
    rows = {r['partfield_id']: r for r in annotation['regions']}
    for view in meta['selection']['views']:
        rgb = np.asarray(Image.open(render / 'rgb' / f'view_{view:02d}.png').convert('RGB'))
        mask = np.asarray(Image.open(render / 'region_ids' / f'view_{view:02d}.png'))
        shade = rgb.max(axis=2).astype(float) / 255
        result = np.full_like(rgb, 255)
        for region in meta['regions']:
            hit = mask == region['mask_value']
            row = rows[region['partfield_id']]
            key = row['label'] if row['status'] == 'named' else (row['status'], row['partfield_id'])
            result[hit] = ((0.55 + 0.45 * shade[hit, None]) * colors[key]).astype(np.uint8)
        tile = Image.new('RGB', (rgb.shape[1], rgb.shape[0] + 30), 'white')
        tile.paste(Image.fromarray(result), (0, 30))
        ImageDraw.Draw(tile).text((8, 8), f'Camera {view}', fill='black')
        images.append(tile)
    canvas = Image.new('RGB', (sum(i.width for i in images), max(i.height for i in images)), 'white')
    x = 0
    for im in images:
        canvas.paste(im, (x, 0)); x += im.width
    DERIVED.mkdir(parents=True, exist_ok=True)
    dest = DERIVED / (entry['mesh'] + '-same-label.png')
    canvas.save(dest, optimize=True)
    return dest

STYLE = '''<style>body{font:16px/1.5 system-ui,sans-serif;color:#17212b;max-width:1450px;margin:auto;padding:1rem}a{color:#145c94}nav{display:flex;gap:1em;flex-wrap:wrap;border-bottom:1px solid #bbb;padding:.7em 0}img{max-width:100%;height:auto}.global{border:1px solid #ddd}table{border-collapse:collapse;width:100%}td,th{padding:.5em;border-bottom:1px solid #ddd;text-align:left;vertical-align:top}.swatch{display:inline-block;width:1.2em;height:1.2em;border:1px solid #333;vertical-align:middle}.badge{padding:.15em .4em;border-radius:.3em;background:#dcefe1}.ambiguous{background:#ffdf9a}.insufficient_visibility{background:#e3ddf2}.region{border:1px solid #ccc;border-radius:.4em;margin:1.5em 0;padding:1em}.region img{width:100%}.meta{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:1em}.meta p{margin:.2em 0}.notice{background:#fff4d6;padding:.8em}small{color:#475569}</style>'''
HEADER = '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'+STYLE
manifest = json.loads((PILOT / 'manifest.json').read_text())
entries = manifest['entries']
assert len(entries) == 13 and all(e['status'] == 'validated' for e in entries)
frozen = {}
for line in (PILOT / 'annotation-sha256.txt').read_text().splitlines():
    digest, filename = line.split(None, 1)
    frozen[Path(filename.strip()).name] = digest
assert len(frozen) == len(entries)
REVIEW.mkdir(exist_ok=True)
summaries = []
for index, entry in enumerate(entries):
    name = entry['mesh']; ap = PILOT / 'annotations' / (name + '.json')
    assert sha(ap) == frozen[ap.name], f'Frozen annotation changed: {name}'
    ann = json.loads(ap.read_text()); meta_path = ROOT / entry['metadata']; meta = json.loads(meta_path.read_text())
    packet = ROOT / entry['packet']; pkt = json.loads((packet / 'packet.json').read_text())
    assert sha(packet / 'packet.json') == entry['packet_sha256'] and sha(meta_path) == ann['metadata_sha256'] == pkt['metadata_sha256']
    assert all(sha(packet / f) == h for f, h in pkt['hashes'].items())
    assert {r['partfield_id'] for r in ann['regions']} == {r['partfield_id'] for r in meta['regions']}
    by_id = {r['partfield_id']: r for r in meta['regions']}
    color_map = {}; next_color = 0
    for row in ann['regions']:
        key = row['label'] if row['status'] == 'named' else (row['status'], row['partfield_id'])
        if key not in color_map:
            color_map[key] = COLORS[next_color]; next_color += 1
    merged = sheet(entry, ann, meta, color_map)
    previous = entries[(index-1) % len(entries)]['mesh']; following = entries[(index+1) % len(entries)]['mesh']
    nav = f'<nav><a href="index.html">All meshes</a><a href="{esc(previous)}.html">← {esc(previous)}</a><a href="{esc(following)}.html">{esc(following)} →</a><span>{index+1} / {len(entries)}</span></nav>'
    table=[]; details=[]
    for row in ann['regions']:
        rid=row['partfield_id']; original=by_id[rid]['color_rgb']; key=row['label'] if row['status']=='named' else (row['status'],rid); group=color_map[key]; status=row['status']; label=row['label'] if row['label'] is not None else status.replace('_',' ')
        swatch=lambda c: '<span class="swatch" style="background:rgb(%s)"></span>' % ','.join(map(str,c))
        table.append(f'<tr><td><a href="#region-{rid}">{rid}</a></td><td>{swatch(original)}</td><td>{swatch(group)}</td><td><span class="badge {esc(status)}">{esc(status.replace("_"," "))}</span></td><td>{esc(label)}</td></tr>')
        image_path=packet/f'region_{rid}.png'
        img = f'<a href="{link(image_path)}"><img loading="lazy" src="{link(image_path)}" alt="Highlighted region {rid}, selected camera views"></a>' if image_path.exists() else '<p>No highlighted image exists for this region.</p>'
        details.append(f'<section class="region" id="region-{rid}"><h3>Region {rid}: {esc(label)}</h3><div class="meta"><p><b>Status:</b> {esc(status.replace("_"," "))}<br><b>Supporting cameras:</b> {esc(", ".join(map(str,row["views"])) or "none")}</p><p><b>Description:</b> {esc(row["description"])}</p><p><b>Justification:</b> {esc(row["justification"])}</p><p><b>Uncertainty:</b> {esc(row["uncertainty"])}</p></div>{img}</section>')
    body=f'''<title>{esc(name)} — anatomical review</title>{nav}<h1>{esc(name)}</h1><p>Frozen original annotation. Follow a region ID to inspect its evidence and reasoning. Highlight images label each camera as qualified or context only.</p><h2>Original geometric segmentation</h2><img class="global" src="{link(packet/'global.png')}" alt="Original segmentation, selected camera views"><h2>Same anatomical label, same color</h2><p>Named regions with exactly matching labels share a color. Unnamed regions retain separate colors; their status is shown in the legend. Camera views and original region boundaries come from the existing render masks.</p><img class="global" src="{link(merged)}" alt="Selected camera views recolored by anatomical label"><h2>Region legend</h2><table><thead><tr><th>Original ID</th><th>Original color</th><th>Label color</th><th>Status</th><th>Anatomical label</th></tr></thead><tbody>{''.join(table)}</tbody></table><h2>Individual region evidence</h2>{''.join(details)}{nav}</html>'''
    write(REVIEW/(name+'.html'),HEADER+body)
    counts={s:sum(r['status']==s for r in ann['regions']) for s in ('named','ambiguous','insufficient_visibility')}
    v=json.loads((PILOT/'validation'/(name+'.json')).read_text())
    summaries.append(f'<tr><td><a href="{esc(name)}.html">{esc(name)}</a></td><td>{counts["named"]}</td><td>{counts["ambiguous"]}</td><td>{counts["insufficient_visibility"]}</td><td>{v["coverage"]:.1%}</td></tr>')
write(REVIEW/'index.html', HEADER+'''<title>Partial shape anatomical pilot</title><h1>Partial shape anatomical pilot</h1><p>Thirteen frozen annotations, each linked to its original segmentation, recolored views and individual region evidence. Select a mesh to review.</p><p class="notice">The gallery reads local packet images and generated label-colored views under <code>results/semantic_overlap/</code>; those large assets are not committed. See the pilot README to rebuild the derived views.</p><table><thead><tr><th>Mesh</th><th>Named</th><th>Ambiguous</th><th>Insufficient visibility</th><th>Named vertex coverage</th></tr></thead><tbody>'''+''.join(summaries)+'</tbody></table></html>')
print(f'Built {len(entries)} mesh pages and index; images in {DERIVED}')
