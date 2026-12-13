"""Build local category-colored views and review pages for completed annotations."""
import html, json, os
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from validate import ROOT, OUT, PILOT, validate

COLORS = {'head':(31,119,180), 'neck':(255,127,14), 'torso':(44,160,44), 'hindquarters':(214,39,40), 'foreleg':(148,103,189), 'hind leg':(140,86,75), 'tail':(227,119,194), None:(128,128,128)}
review=OUT/'review'; review.mkdir(exist_ok=True)
derived=ROOT/'results/semantic_overlap/anatomical-model/review'; derived.mkdir(parents=True,exist_ok=True)
entries=json.loads((PILOT/'manifest.json').read_text())['entries']; index=[]
def link(p): return html.escape(os.path.relpath(p,review),quote=True)
def esc(s): return html.escape(str(s))
for e in entries:
 name=e['mesh']; ap=OUT/'annotations'/f'{name}.json'
 if not ap.exists(): continue
 validate(name)
 ann=json.loads(ap.read_text()); rows={r['partfield_id']:r for r in ann['regions']}
 meta=json.loads((ROOT/e['metadata']).read_text()); render=(ROOT/e['metadata']).parent; packet=ROOT/e['packet']; tiles=[]
 for view in meta['selection']['views']:
  rgb=np.asarray(Image.open(render/'rgb'/f'view_{view:02d}.png').convert('RGB')); mask=np.asarray(Image.open(render/'region_ids'/f'view_{view:02d}.png')); shade=rgb.max(axis=2)/255.; out=np.full_like(rgb,255)
  for region in meta['regions']:
   hit=mask==region['mask_value']; row=rows[region['partfield_id']]; color=np.array(COLORS[row['primary']]); out[hit]=((.55+.45*shade[hit,None])*color).astype('uint8')
   if row['relation']!='single_category':
    yy,xx=np.indices(hit.shape); stripe=hit & ((xx+yy)%16<3); out[stripe]=[35,35,35]
  tile=Image.new('RGB',(rgb.shape[1],rgb.shape[0]+30),'white'); tile.paste(Image.fromarray(out),(0,30)); ImageDraw.Draw(tile).text((8,8),f'Camera {view}',fill='black'); tiles.append(tile)
 sheet=Image.new('RGB',(sum(t.width for t in tiles),max(t.height for t in tiles)),'white'); x=0
 for tile in tiles: sheet.paste(tile,(x,0)); x+=tile.width
 path=derived/f'{name}.png'; sheet.save(path,optimize=True)
 parts=[]
 for r in ann['regions']:
  img=packet/f'region_{r["partfield_id"]}.png'
  evidence=next(x for x in meta['selection']['regions'] if x['partfield_id']==r['partfield_id'])
  flag='<p><b>Review flag:</b> This preserved unknown record has qualifying views; its visibility justification conflicts with the metadata.</p>' if r['relation']=='unknown' and any(v['qualified'] for v in evidence['images']) else ''
  parts.append(f'<section><h2>Region {r["partfield_id"]}: {esc(r["relation"])}</h2><p>Primary: {esc(r["primary"])}; secondary: {esc(r["secondary"])}; alternatives: {esc(r["alternatives"])}; confidence: {esc(r["confidence"])}; cameras: {esc(r["views"])}</p><p>{esc(r["justification"])}</p>{flag}<img src="{link(img)}" alt="Highlighted region"></section>')
 legend=' '.join(f'<span style="color:rgb{c}">■</span> {esc(k or "unknown")}' for k,c in COLORS.items())
 page=f'<meta charset="utf-8"><style>body{{font:16px system-ui;max-width:1450px;margin:auto}}img{{max-width:100%}}section{{border-top:1px solid #aaa}}</style><a href="index.html">All meshes</a><h1>{esc(name)}</h1><p>{legend}</p><p>Diagonal dark stripes identify compositions, uncertainty and unknown regions; see individual records for details. Colors indicate the primary category, gray indicates no primary.</p><h2>Original global views</h2><img src="{link(packet/"global.png")}"><h2>Anatomical categories</h2><img src="{link(path)}">'+''.join(parts)
 (review/f'{name}.html').write_text(page); index.append(f'<li><a href="{esc(name)}.html">{esc(name)}</a></li>')
(review/'index.html').write_text('<meta charset="utf-8"><h1>Anatomical model: visual review</h1><p>Thirteen independently classified partial meshes. Images require the local packets and renders.</p><ul>'+''.join(index)+'</ul>')
