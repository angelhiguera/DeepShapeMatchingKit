"""Prepare ChatGPT image inputs, optionally query a VLM, and import a reviewed response."""
import argparse
import base64
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

from PIL import Image, ImageDraw, ImageFont

from export_annotation import digest, validated_labels


def image_row(paths, captions, dest):
    tile = 512
    sheet = Image.new("RGB", (tile * len(paths), tile + 40), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (path, caption) in enumerate(zip(paths, captions, strict=True)):
        if path:
            with Image.open(path) as src:
                src.thumbnail((tile, tile))
                sheet.paste(src, (i * tile, 40))
        draw.text((i * tile + 8, 8), caption, fill="black", font=ImageFont.load_default(size=18))
    sheet.save(dest)


def prepare(metadata, out):
    manifest = json.loads(metadata.read_text())
    root = metadata.parent
    selected = manifest["selection"]
    out.mkdir(parents=True, exist_ok=False)
    prompt = Path(__file__).with_name("annotation_prompt.md").read_text().split("## Caller provenance")[0]
    images = ["global.png"]
    views = selected["views"]
    image_row([root / "rgb" / f"view_{v:02d}.png" for v in views],
              [f"Global view {v}" for v in views], out / images[0])
    ids = []
    for region in selected["regions"]:
        rid = region["partfield_id"]
        ids.append(rid)
        entries = region["images"]
        if entries:
            name = f"region_{rid}.png"
            captions = [f"ID {rid} | view {im['view']} | " +
                        ("qualified" if im["qualified"] else "context only") for im in entries]
            image_row([root / im["path"] for im in entries], captions, out / name)
            images.append(name)
    (out / "prompt.txt").write_text(prompt + f"\nRequired PartField IDs: {ids}\n")
    packet = dict(metadata_sha256=digest(metadata), images=images,
                  hashes={name: digest(out / name) for name in images + ["prompt.txt"]})
    (out / "packet.json").write_text(json.dumps(packet, indent=2) + "\n")


def write_new(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "query", "import"])
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument("--packet", required=True, type=Path)
    parser.add_argument("--model")
    parser.add_argument("--response", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--annotator")
    parser.add_argument("--segmentation-version")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.metadata, args.packet)
        return
    packet = json.loads((args.packet / "packet.json").read_text())
    if packet["metadata_sha256"] != digest(args.metadata) or any(
        digest(args.packet / name) != checksum for name, checksum in packet["hashes"].items()
    ):
        raise ValueError("Inputs differ from prepared packet")
    if args.action == "query":
        if not (args.model and args.response and os.getenv("OPENAI_API_KEY")):
            parser.error("query requires --model, --response and OPENAI_API_KEY")
        content = [{"type": "text", "text": (args.packet / "prompt.txt").read_text()}]
        for name in packet["images"]:
            encoded = base64.b64encode((args.packet / name).read_bytes()).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}})
        request = Request("https://api.openai.com/v1/chat/completions",
                          headers={"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
                                   "Content-Type": "application/json"},
                          data=json.dumps(dict(model=args.model, messages=[dict(role="user", content=content)],
                                               response_format={"type": "json_object"})).encode())
        with urlopen(request, timeout=180) as reply:
            result = json.load(reply)
        response = json.loads(result["choices"][0]["message"]["content"])
        response["api_model"] = result["model"]
        response["api_response_id"] = result["id"]
    else:
        if not all((args.response, args.out, args.annotator, args.segmentation_version)):
            parser.error("import requires --response, --out, --annotator and --segmentation-version")
        response = json.loads(args.response.read_text())
    manifest = json.loads(args.metadata.read_text())
    validated_labels(response, manifest, [r["partfield_id"] for r in manifest["regions"]])
    if args.action == "query":
        write_new(args.response, response)
    else:
        response.update(metadata_sha256=digest(args.metadata), packet_sha256=digest(args.packet / "packet.json"),
                        annotator=args.annotator, segmentation_version=args.segmentation_version,
                        prompt_version="partialsmal-v1/" + packet["hashes"]["prompt.txt"])
        write_new(args.out, response)


if __name__ == "__main__":
    main()
