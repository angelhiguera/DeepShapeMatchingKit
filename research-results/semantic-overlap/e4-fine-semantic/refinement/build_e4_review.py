#!/usr/bin/env python3
"""Build a local, offline E3/E4 review gallery from the already exported regions.csv."""
import argparse
import csv
import html
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path('research-results/semantic-overlap/anatomical-expansion-v1')
EXPORT = Path('results/semantic_overlap/e4-fine-v1')

def esc(s): return html.escape(str(s), quote=True)

STYLE = '''
:root{color-scheme:light dark;--border:#8885;--muted:#888;--accent:#147d78}
*{box-sizing:border-box}body{font:15px/1.5 system-ui,sans-serif;max-width:1320px;margin:0 auto;padding:24px}
h1{font-size:26px;margin:10px 0}h2{font-size:19px;margin:22px 0 8px}p{margin:8px 0}a{color:inherit;text-underline-offset:3px}small,.muted{color:var(--muted)}
nav{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}input,select,button{font:inherit;padding:8px 10px;border:1px solid var(--border);border-radius:8px;background:transparent;color:inherit}input{min-width:220px;flex:1}button{cursor:pointer}
.filters{display:flex;gap:8px;flex-wrap:wrap;margin:15px 0;align-items:center} .summary{display:flex;gap:12px;flex-wrap:wrap;margin:16px 0}.summary span{border:1px solid var(--border);padding:10px 15px;border-radius:9px}.summary strong{font-size:20px;display:block}
.views{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:15px}.views img,.region img{display:block;width:100%;height:auto;background:white;border-radius:6px}.views figure{margin:0;border:1px solid var(--border);padding:10px;border-radius:9px}figcaption{font-weight:600;margin-bottom:8px}
.region{border:1px solid var(--border);border-radius:10px;margin:12px 0;padding:14px;display:grid;grid-template-columns:minmax(220px,.8fr) minmax(270px,1.2fr);gap:20px;align-items:start}.region h3{margin:0 0 10px;font-size:17px}.region dl{margin:0;display:grid;grid-template-columns:100px 1fr;gap:5px 10px}.region dt{color:var(--muted)}.region dd{margin:0}.fine{color:#147d78;font-weight:650;font-size:17px}.original{border-left:3px solid var(--border);padding-left:12px;margin:10px 0}.excluded{opacity:.82}.tag{border:1px solid var(--border);border-radius:12px;padding:2px 8px;font-size:12px;display:inline-block}.tag.active{border-color:var(--accent);color:var(--accent)}
table{width:100%;border-collapse:collapse;font-size:14px}th,td{text-align:left;padding:9px 10px;border-bottom:1px solid var(--border);vertical-align:top}th{position:sticky;top:0;background:Canvas}td:nth-child(2){font-variant-numeric:tabular-nums}tr[hidden],article[hidden]{display:none}.tablewrap{overflow:auto}.labels{max-width:590px}.legend{font-size:13px}.notice{border-left:3px solid #b7791f;padding:5px 10px}.jump{display:flex;gap:12px;flex-wrap:wrap}
@media(prefers-color-scheme:dark){.fine,.tag.active{color:#62d4c7}}@media(max-width:700px){body{padding:12px}.region{grid-template-columns:1fr}.region dl{grid-template-columns:85px 1fr}}
'''

def page(title,body,js=''):
    return '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>'+esc(title)+'</title><style>'+STYLE+'</style></head><body>'+body+'<script>'+js+'</script></body></html>'

FILTER_JS = '''
function filter(){let q=document.getElementById('q').value.toLowerCase().trim().split(/\\s+/).filter(Boolean);let s=document.getElementById('split')?.value||'';let e=document.getElementById('eligible')?.value||'';let c=document.getElementById('category')?.value||'';let count=0;document.querySelectorAll('[data-search]').forEach(r=>{let ok=q.every(t=>r.dataset.search.includes(t))&&(!s||r.dataset.split===s)&&(!e||r.dataset.eligible===e)&&(!c||r.dataset.category===c);r.hidden=!ok;if(ok)count++});document.getElementById('count').textContent=count+' visible';}document.querySelectorAll('.filters input,.filters select').forEach(el=>el.addEventListener('input',filter));filter();
'''

def extract_gallery(raw):
    # Match the exact markup emitted by frozen build_review.py (5afd770).
    views = []
    for heading in ('Original global views','Anatomical categories'):
        m = re.search(r'<h2>'+heading+r'</h2>\s*<img\s+src="(data:image/[^\"]+)"', raw)
        if not m: raise ValueError(f'Original gallery lacks {heading}')
        views.append(m.group(1))
    blocks = {}
    for match in re.finditer(r'<details><summary>Region (\d+) · .*?</summary>(.*?)</details>', raw, re.S):
        rid = int(match[1]); block = match[2]
        if rid in blocks: raise ValueError(f'Duplicate gallery region {rid}')
        image = re.search(r'<img\b[^>]*\bsrc="(data:image/[^\"]+)"',block)
        blocks[rid] = (image[1] if image else None, 'Review flag:' in block, block)
    return views,blocks

def controls(categories, include_split=False):
    return '<div class="filters"><input id="q" type="search" placeholder="Search mesh, ID, or label…" aria-label="Search"><select id="category"><option value="">All E3 categories</option>'+''.join(f'<option>{esc(c)}</option>' for c in categories)+'</select>'+('<select id="split"><option value="">All splits</option><option>fitting</option><option>validation</option></select>' if include_split else '')+'<select id="eligible"><option value="">All regions</option><option value="yes">Eligible only</option><option value="no">Excluded only</option></select><span id="count" class="muted"></span></div>'

def attrs(r):
    hay=' '.join(str(r.get(k,'')) for k in ('mesh','partfield_id','coarse','derived_name','canonical_name','original_description','relation','confidence')).lower()
    return f'data-search="{esc(hay)}" data-split="{esc(r["split"])}" data-category="{esc(r["coarse"] or "unknown")}" data-eligible="{"yes" if int(r["eligible_vertices"]) else "no"}"'

def render_mesh(name, rows, raw, names):
    views,blocks=extract_gallery(raw)
    ids={int(r['partfield_id']) for r in rows}
    if ids!=set(blocks):raise ValueError(f'{name}: gallery/CSV region mismatch {ids^set(blocks)}')
    pos=names.index(name);prev=names[pos-1] if pos else None;nxt=names[pos+1] if pos+1<len(names) else None
    body='<nav><a href="index.html">← All meshes</a><div class="jump">'+(f'<a href="{prev}.html">← Previous</a>' if prev else '')+(f'<a href="{nxt}.html">Next →</a>' if nxt else '')+'</div></nav>'
    body+=f'<h1>{esc(name)}</h1><p class="muted">{esc(rows[0]["split"])} · {len(rows)} original regions · {sum(int(r["eligible_vertices"])>0 for r in rows)} eligible regions · {sum(int(r["eligible_vertices"]) for r in rows):,} eligible vertices</p>'
    body+='<div class="views">'+''.join(f'<figure><figcaption>{esc(label)}</figcaption><img src="{src}" alt="{esc(label)}"></figure>' for label,src in zip(('Original PartField segmentation','E3 anatomical categories'),views))+'</div>'
    body+='<p class="muted">The second image retains E3 colors; E4 names are shown beside the original orange region highlights below. No new segmentation or rendering.</p>'
    body+='<h2>Region-by-region review</h2>'+controls(sorted({r['coarse'] or 'unknown' for r in rows}))
    for r in rows:
        rid=int(r['partfield_id']);n=int(r['eligible_vertices']);fine=r['canonical_name'];image,flag,block=blocks[rid]
        # Confirm original text is identical after HTML decoding, without relying on a paraphrase.
        if esc(r['original_description']) not in block and r['original_description'] not in html.unescape(block):raise ValueError(f'{name}:{rid}: original justification differs from gallery')
        body+=f'<article class="region {"" if n else "excluded"}" id="r{rid}" {attrs(r)}><div><h3>Region {rid} <span class="tag {"active" if n else ""}">{"Eligible" if n else "Excluded"}</span></h3><dl><dt>E3 category</dt><dd>{esc(r["coarse"] or "unknown")}</dd><dt>E4 label</dt><dd class="fine">{esc(fine) if n else "— not used"}</dd><dt>Relation</dt><dd>{esc(r["relation"])}</dd><dt>Confidence</dt><dd>{esc(r["confidence"])}</dd><dt>Vertices</dt><dd>{n:,} eligible</dd></dl>'
        if n and r['derived_name']!=fine:body+=f'<p class="muted">Extracted name: {esc(r["derived_name"])} (canonicalized for grouping)</p>'
        body+=f'<p class="original"><strong>Astra — original justification</strong><br>{esc(r["original_description"])}</p>'
        if flag:body+='<p class="notice">Original gallery flags a visibility-evidence discrepancy. The frozen eligibility remains unchanged.</p>'
        body+='</div>'+ (f'<img loading="lazy" src="{image}" alt="Original highlighted PartField region {rid}">' if image else '<p class="muted">No original highlight available.</p>')+'</article>'
    return page(name+' — E3 / E4',body,FILTER_JS)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,default=Path.cwd());p.add_argument('--out',type=Path,default=Path('results/semantic_overlap/e4-review'));a=p.parse_args()
    root=a.repo.resolve();out=(root/a.out).resolve();src=root/BASE;export=root/EXPORT
    if out.exists():raise FileExistsError(f'Use a fresh output directory (already exists: {out})')
    if src==out or src in out.parents or export==out or export in out.parents:raise ValueError('Refusing to write into frozen source or embedding export')
    with (export/'regions.csv').open(newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
    summary=json.loads((export/'summary.json').read_text());assert summary['identical_vertex_eligibility'] is True
    cov=json.loads((src/'coverage.json').read_text())['meshes'];by=defaultdict(list)
    for r in rows:by[r['mesh']].append(r)
    assert set(by)==set(cov) and len(by)==95
    assert len(rows)==760 and sum(int(r['eligible_vertices'])>0 for r in rows)==474
    assert len({r['canonical_name'] for r in rows if int(r['eligible_vertices'])>0})==138
    assert all(int(r['eligible_vertices'])==0 or r['canonical_name'] for r in rows)
    for name,rs in by.items():
        assert len(rs)==8 and len({r['partfield_id'] for r in rs})==8
        assert sum(int(r['eligible_vertices']) for r in rs)==cov[name]['coverage'].get('high_single',0)
        assert all(r['source_annotation_sha256']==cov[name]['annotation_sha256'] for r in rs)
    names=sorted(by);out.mkdir(parents=True,exist_ok=False)
    for name in names:
        rs=sorted(by[name],key=lambda r:int(r['partfield_id']));raw=(src/'review'/f'{name}.html').read_text(encoding='utf-8');(out/f'{name}.html').write_text(render_mesh(name,rs,raw,names),encoding='utf-8')
    body='<h1>PartField annotation review — E3 vs E4</h1><p>Frozen anatomical annotation → derived fine-grained text. Search by animal, region ID, anatomical category or E4 label. Click a region to inspect its original highlight and Astra description.</p><div class="summary"><span><strong>95</strong>meshes</span><span><strong>760</strong>original regions</span><span><strong>474</strong>eligible regions</span><span><strong>138</strong>canonical E4 names</span></div>'
    body+='<p class="muted">Source commit 5afd770. E4 is a text-only refinement, not a new visual annotation. Eligibility is identical to E3.</p><h2>Meshes</h2><div class="jump">'+ ' '.join(f'<a href="{name}.html">{esc(name)}</a>' for name in names)+'</div><h2>All regions</h2>'+controls(sorted({r['coarse'] or 'unknown' for r in rows}),True)+'<div class="tablewrap"><table><thead><tr><th>Mesh</th><th>ID</th><th>E3</th><th>E4 canonical label</th><th>Astra original description</th><th>Eligible vertices</th></tr></thead><tbody>'
    for r in sorted(rows,key=lambda r:(r['mesh'],int(r['partfield_id']))):
        n=int(r['eligible_vertices']);body+=f'<tr {attrs(r)}><td><a href="{esc(r["mesh"])}.html#r{int(r["partfield_id"])}">{esc(r["mesh"])}</a><br><small>{esc(r["split"])}</small></td><td>{int(r["partfield_id"])}</td><td>{esc(r["coarse"] or "unknown")}</td><td class="{"fine" if n else "muted"}">{esc(r["canonical_name"]) if n else "— excluded"}</td><td>{esc(r["original_description"])}</td><td>{n:,}</td></tr>'
    body+='</tbody></table></div>'
    (out/'index.html').write_text(page('E3/E4 annotation review',body,FILTER_JS),encoding='utf-8');print(f'Generated {len(names)} mesh pages and index: {out / "index.html"}')

if __name__=='__main__':main()
