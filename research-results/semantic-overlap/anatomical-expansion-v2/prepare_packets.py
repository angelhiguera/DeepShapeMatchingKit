"""Recreate the train-only PartField inputs or render the retrieved bundles locally."""
import argparse
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

from PIL import Image, ImageDraw, ImageFont

from freeze import LOCAL, OLD, ROOT, checked, manifest, read
sys.path.insert(0, str(ROOT / 'scripts/semantic_overlap'))
from local_batch import process


def inspect_sheet(folder):
    meta = read(folder / 'render/metadata.json')
    selection = meta['selection']
    tiles = [('global', selection['views'], 'global.png')]
    for reg in selection['regions']:
        rid = reg['partfield_id']
        views = [str(i['view']) + ('' if i['qualified'] else '*') for i in reg['images']]
        tiles.append((str(rid), views, f'region_{rid}.png'))
    sheet = Image.new('RGB', (1080, 1040), 'white')
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=17)
    for k, (label, views, name) in enumerate(tiles):
        x, y = k % 2 * 540, k // 2 * 208
        draw.text((x+4, y), f'{label}     cameras '+', '.join(map(str, views)), font=font, fill='black')
        path = folder / 'packet' / name
        if path.exists():
            with Image.open(path) as im:
                thumb = im.crop((0, 40, im.width, im.height))
                thumb.thumbnail((540, 184))
                sheet.paste(thumb, (x, y+24))
    sheet.save(folder / 'inspection.jpg', quality=92)


def main(action):
    provenance = read(OLD / 'provenance.json')
    for path, h in provenance['scripts'].items():
        checked(ROOT / path, h)
    for i, batch in enumerate(manifest['annotation_batches'], 1):
        folder = LOCAL / f'batch-{i:02}'
        names = batch['selected']
        specs = {n: {k:v for k,v in manifest['meshes'][n].items() if k != 'split'} for n in names}
        if action == 'inventory':
            folder.mkdir(parents=True, exist_ok=True)
            blob = json.dumps(dict(selected=names, meshes=specs), indent=2)+'\n'
            path = folder / 'manifest.json'
            if path.exists() and path.read_text() != blob:
                raise ValueError(f'Existing inventory differs at {path}')
            path.write_text(blob)
            for name in ('partfield_pilot.sbatch','partfield_batch.py','export_annotation.py'):
                shutil.copyfile(ROOT / 'scripts/semantic_overlap' / name, folder / name)
        else:
            assert read(folder / 'partfield/batch.json')['provenance'] == provenance['partfield']
            opts = SimpleNamespace(bundles=folder/'partfield/bundles', stage='prepare', work=folder/'local',
                                   annotations=folder/'unused-exports', reviews=folder/'unused-reviews')
            for n in names:
                process(opts, n, specs[n])
                inspect_sheet(opts.work / n)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('inventory','render'))
    main(parser.parse_args().action)
