"""Build a one-mesh offline viewer from a local PartialSMAL report. No dependencies."""
import argparse
import base64
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
WOLF = "cuts_4_wolf_03"


def read_mesh(source, name):
    text = source.read_text(encoding="utf-8")
    match = re.search(r"""<script\b[^>]*\bid=["']payload["'][^>]*>(.*?)</script>""",
                      text, re.S | re.I)
    data = json.loads(match[1] if match else text)
    if "pairs" in data:
        meshes = [m for p in data["pairs"] for m in (p["meshes"] if isinstance(p, dict) else p)]
    else:
        meshes = [data]
    selected = next((m for m in meshes if m["name"] == name), None)
    if selected is None:
        raise ValueError(f"{name} missing. Available: {', '.join(m['name'] for m in meshes)}")
    mesh = {k: selected[k] for k in ("name", "xyz", "faces", "label")}
    xyz, faces, label = (base64.b64decode(mesh[key], validate=True)
                         for key in ("xyz", "faces", "label"))
    if not label or len(xyz) != 12 * len(label) or not faces or len(faces) % 6:
        raise ValueError("Expected float32 vertices, uint16 faces and int8 labels.")
    if "label_sided" in selected:
        sided = selected["label_sided"]
        if not isinstance(sided, list) or len(sided) != len(label) or not all(
                isinstance(s, str) for s in sided):
            raise ValueError("Expected one side-aware region name per vertex.")
        mesh["label_sided"] = sided
    return mesh


def bundle(mesh):
    html = (HERE / "index.html").read_text(encoding="utf-8")
    payload = json.dumps(mesh, separators=(",", ":"), ensure_ascii=True).replace("<", r"\u003c")
    html = html.replace('id="meshData">null', 'id="meshData">' + payload)
    for filename in ("geometry.js", "viewer.js"):
        script = (HERE / filename).read_text(encoding="utf-8")
        html = html.replace(f'<script src="{filename}"></script>', f"<script>\n{script}\n</script>")
    return html


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Local HTML report or single mesh JSON")
    parser.add_argument("output", type=Path, help="New HTML file outside the repository")
    parser.add_argument("--mesh", default=WOLF)
    args = parser.parse_args()
    mesh = read_mesh(args.source, args.mesh)
    with args.output.open("x", encoding="utf-8") as handle:
        handle.write(bundle(mesh))
    print(f"Saved {mesh['name']} to {args.output}")
