"""Format the original packet images and camera IDs for one independent inspection."""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from prepare import read


def inspection(base, destination):
    selection = read(base / "render/metadata.json")["selection"]
    panels = [("Global", selection["views"], "global.png")]
    for region in selection["regions"]:
        rid = region["partfield_id"]
        views = [
            str(im["view"]) + ("" if im["qualified"] else "*")
            for im in region["images"]
        ]
        panels.append((str(rid), views, f"region_{rid}.png"))
    sheet = Image.new("RGB", (960, 900), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=17)
    for k, (label, views, filename) in enumerate(panels):
        x, y = k % 2 * 480, k // 2 * 180
        draw.text(
            (x + 4, y),
            f"{label}   cameras {','.join(map(str,views))}",
            fill="black",
            font=font,
        )
        path = base / "packet" / filename
        if not path.exists():
            if views:
                raise FileNotFoundError(path)
            continue
        with Image.open(path) as original:
            tile = original.crop((0, 40, original.width, original.height))
            tile.thumbnail((480, 156))
            sheet.paste(tile, (x, y + 21))
    sheet.save(destination, quality=92)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh_packet_root", type=Path)
    parser.add_argument("output_jpeg", type=Path)
    args = parser.parse_args()
    inspection(args.mesh_packet_root, args.output_jpeg)
